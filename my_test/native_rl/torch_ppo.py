"""Standalone PyTorch PPO for the authentic native Taisei environment.

No toy physics, no Gymnasium or SB3 dependency. Full episodes must come from
TaiseiEnv and its native C backend. PPO numerical tests are not game validation.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import math
import os
import pathlib
import random
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.optim import Adam
from .env import EnvConfig, TaiseiEnv, REWARD_V2_DEFAULTS
from .ppo_v2 import (movement_action_mask, apply_movement_mask, categorical_kl, kl_coef,
                     game_seed, WALL_MASK_VERSION)

SKILL_ACTION_MASK_VERSION = 'taisei_skill_mask_v2_respawn'
SKILL_NONE, SKILL_BOMB, SKILL_SPECIAL = 0, 1, 2
SKILL_BOMB_STOCK_INDEX = 3
SKILL_STORED_POWER_INDEX = 5
SKILL_BOMB_ACTIVE_INDEX = 7
SKILL_SURGE_ACTIVE_INDEX = 8
SKILL_ALIVE_INDEX = 0
SKILL_BOSS_PHASE_INDEX = 4
SKILL_EXTRA_PHASE = 5
SKILL_RESPAWN_TIMER_INDEX = 2
SKILL_SPECIAL_POWER_THRESHOLD = 0.5


def skill_action_mask(obs):
    """Return v2 [none, bomb, special] validity from verified Reimu A state."""
    state = obs['skill_state']
    alive = bool(state[SKILL_ALIVE_INDEX])
    bomb_active = bool(state[SKILL_BOMB_ACTIVE_INDEX])
    surge_active = bool(state[SKILL_SURGE_ACTIVE_INDEX])
    bombs_available = state[SKILL_BOMB_STOCK_INDEX] > 0
    respawn_timer = obs['timing'][SKILL_RESPAWN_TIMER_INDEX]
    extra_spell = int(obs['boss'][SKILL_BOSS_PHASE_INDEX]) == SKILL_EXTRA_PHASE
    special_power = state[SKILL_STORED_POWER_INDEX] >= SKILL_SPECIAL_POWER_THRESHOLD
    return [True,
            bombs_available and not bomb_active and respawn_timer <= 0 and not extra_spell,
            alive and not bomb_active and not surge_active and special_power]


_skill_action_mask_for_obs = skill_action_mask


def apply_skill_action_mask(skill_logits, skill_masks):
    """Set unavailable skill logits to -inf; none-valid keeps Categorical finite."""
    masks = torch.as_tensor(skill_masks, dtype=torch.bool, device=skill_logits.device)
    if masks.shape != skill_logits.shape:
        raise ValueError('Skill action mask shape must match skill logits')
    if not torch.all(masks.any(dim=-1)):
        raise ValueError('Every skill action mask must leave at least one action valid')
    return skill_logits.masked_fill(~masks, -torch.inf)


def features(obs):
    return np.asarray(obs['player'] + obs['boss'] +
        [v for bullet in obs['bullets'] for v in bullet] +
        [v for laser in obs['lasers'] for v in laser] +
        [obs['projectile_count']/1000.0, obs['laser_count']/50.0], dtype=np.float32)


def skill_features(obs):
    """Legacy threat vector followed by survival/skill timing; never reward telemetry."""
    return np.concatenate((features(obs), np.asarray(
        obs['timing'] + obs['skill_state'], dtype=np.float32)))


class ActorCritic(nn.Module):
    def __init__(self, input_dim, actions=18, width=128):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(input_dim, width), nn.Tanh(),
                                  nn.Linear(width, width), nn.Tanh())
        self.actor = nn.Linear(width, actions)
        self.critic = nn.Linear(width, 1)

    def forward(self, obs):
        z = self.base(obs)
        return self.actor(z), self.critic(z).squeeze(-1)


class SkillActorCritic(nn.Module):
    """Independent movement and consumable-skill categorical heads."""
    def __init__(self, input_dim, actions=18, skills=3, width=128):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(input_dim, width), nn.Tanh(),
                                  nn.Linear(width, width), nn.Tanh())
        self.actor = nn.Linear(width, actions)
        self.skill_actor = nn.Linear(width, skills)
        self.critic = nn.Linear(width, 1)

    def forward(self, obs):
        z = self.base(obs)
        return self.actor(z), self.skill_actor(z), self.critic(z).squeeze(-1)

    @staticmethod
    def joint_logprob_entropy(move_logits, skill_logits, movement, skill,
                              skill_masks=None):
        joint_logp, entropy, _, _ = SkillActorCritic.joint_logprob_entropy_components(
            move_logits, skill_logits, movement, skill, skill_masks)
        return joint_logp, entropy

    @staticmethod
    def joint_logprob_entropy_components(move_logits, skill_logits, movement,
                                         skill, skill_masks=None):
        move_dist=Categorical(logits=move_logits)
        if skill_masks is not None:
            skill_logits=apply_skill_action_mask(skill_logits, skill_masks)
        skill_dist=Categorical(logits=skill_logits)
        movement_entropy=move_dist.entropy()
        skill_entropy=skill_dist.entropy()
        return (move_dist.log_prob(movement)+skill_dist.log_prob(skill),
                movement_entropy+skill_entropy, movement_entropy, skill_entropy)


def gae(rewards, values, next_values, terminated, truncated,
        gamma=0.995, lam=0.95, discounts=None):
    """GAE with terminal zero-bootstrap, time-limit value-bootstrap,
    and *no* recursion across a reset boundary (including time limits).
    discounts (M18 action repeat, default None = unchanged): per-step discount replacing gamma,
    e.g. gamma_frame ** frames_held for a decision that held its action for that many frames.
    """
    adv = np.empty(len(rewards), dtype=np.float32)
    trace = 0.0
    if discounts is not None:
        if len(discounts)!=len(rewards):
            raise ValueError('discounts must match rewards')
        for t in range(len(rewards)-1, -1, -1):
            g=float(discounts[t])
            delta = float(rewards[t]) + g*(1.0-float(terminated[t]))*float(next_values[t]) - float(values[t])
            if terminated[t] or truncated[t]:
                trace = 0.0
            trace = delta + g*lam*trace
            adv[t] = trace
        return adv, adv+np.asarray(values, dtype=np.float32)
    for t in range(len(rewards)-1, -1, -1):
        delta = float(rewards[t]) + gamma*(1.0-float(terminated[t]))*float(next_values[t]) - float(values[t])
        if terminated[t] or truncated[t]:
            trace = 0.0
        trace = delta + gamma*lam*trace
        adv[t] = trace
    return adv, adv+np.asarray(values, dtype=np.float32)


def repeat_step(env, action, k, gamma_frame):
    """M18 action repeat: hold `action` for up to k one-frame env steps, stopping at the first
    terminal/truncation. Returns (obs, R, terminated, truncated, info, frames, infos, alive) with
    R = sum_i gamma_frame**i * r_i (so potential shaping telescopes to gamma**frames * Phi(s') -
    Phi(s)), info = the last step's info, infos = every step's info, alive = number of post-step
    alive frames."""
    if k<1:
        raise ValueError('action repeat k must be >= 1')
    total=0.0;disc=1.0;infos=[];alive=0
    for i in range(k):
        obs,r,term,trunc,info=env.step(action)
        total+=disc*float(r);disc*=gamma_frame
        infos.append(info);alive+=int(bool(obs['skill_state'][0]))
        if term or trunc:
            break
    return obs,total,term,trunc,info,len(infos),infos,alive


def _rng_state():
    return {'python_rng_state': random.getstate(),
            'numpy_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state()}


class RunningObsNorm(nn.Module):
    """Running mean/std observation normaliser (brief M15). Statistics are buffers (saved in the
    checkpoint) and change ONLY through update(), which train() calls once per rollout AFTER the PPO
    update, so a rollout's old log-probs, its update and its values all use the same statistics.
    Evaluation never calls update(): the statistics are frozen. With count == 0 it is the identity."""
    def __init__(self, dim, clip=10.0, eps=1e-8):
        super().__init__()
        self.clip, self.eps = float(clip), float(eps)
        self.register_buffer('mean', torch.zeros(dim, dtype=torch.float64))
        self.register_buffer('var', torch.ones(dim, dtype=torch.float64))
        self.register_buffer('count', torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, batch):
        x = torch.as_tensor(np.asarray(batch), dtype=torch.float64, device=self.mean.device)
        n = float(x.shape[0])
        if n == 0:
            return
        bm, bv = x.mean(dim=0), x.var(dim=0, unbiased=False)
        tot = self.count + n
        delta = bm - self.mean
        new_mean = self.mean + delta * (n / tot)
        m2 = self.var * self.count + bv * n + delta * delta * (self.count * n / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x):
        if float(self.count) == 0.0:
            return x
        z = (x.to(torch.float64) - self.mean) / torch.sqrt(self.var + self.eps)
        return z.clamp(-self.clip, self.clip).to(x.dtype)


class CoreSkillActorCritic(SkillActorCritic):
    """PPO core fix (brief M15 / E14): separate actor and critic MLPs (each input->128->128, tanh)
    behind a shared running observation normaliser. Same heads and action contract as
    SkillActorCritic (actor trunk = self.base, so isinstance checks and checkpoints keep working);
    the critic has its own trunk self.critic_base."""
    architecture = 'core_v1'

    def __init__(self, input_dim, actions=18, skills=3, width=128):
        super().__init__(input_dim, actions, skills, width)
        self.critic_base = nn.Sequential(nn.Linear(input_dim, width), nn.Tanh(),
                                         nn.Linear(width, width), nn.Tanh())
        self.obs_norm = RunningObsNorm(input_dim)

    def forward(self, obs):
        x = self.obs_norm(obs)
        z = self.base(x)
        return self.actor(z), self.skill_actor(z), self.critic(self.critic_base(x)).squeeze(-1)


def checkpoint(model, optimizer, outfile, config, updates, steps,
               training_state=None, skill_action_mask_version=None):
    outfile = pathlib.Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    tmp = outfile.with_name(outfile.name + '.tmp')
    is_skill=isinstance(model,SkillActorCritic)
    state={'episodes':0,'wins':0,'deaths':0,'grazes':0,**_rng_state()}
    if training_state:
        state.update(training_state)
    payload={'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'input_dim': model.base[0].in_features,
                'actions': model.actor.out_features,
                'width': model.base[0].out_features,
                'policy_type':'skill' if is_skill else 'legacy',
                'config': asdict(config), 'updates': updates, 'steps': steps,
                'training_state':state}
    if is_skill: payload['skills']=model.skill_actor.out_features
    if isinstance(model,CoreSkillActorCritic): payload['architecture']=model.architecture
    if is_skill and skill_action_mask_version is not None:
        payload['skill_action_mask_version']=skill_action_mask_version
    torch.save(payload, tmp)
    os.replace(tmp, outfile)


def _resume_checkpoint(path, cfg, policy_type, total_steps, resume_log,
                       skill_action_mask_version=None):
    path=pathlib.Path(path)
    if not path.is_file(): raise ValueError(f'Resume checkpoint does not exist: {path}')
    try: obj=torch.load(path,map_location='cpu',weights_only=False)
    except Exception as exc: raise ValueError(f'Cannot read resume checkpoint: {exc}') from exc
    expected_policy={'policy_type':policy_type,
        'input_dim':8+6+cfg.max_projectiles*7+cfg.max_laser_samples*4+2+(18 if policy_type=='skill' else 0),
        'actions':18,'width':128}
    if policy_type=='skill':expected_policy['skills']=3
    if policy_type=='skill':
        actual_mask_version=obj.get('skill_action_mask_version')
        if actual_mask_version != skill_action_mask_version:
            raise ValueError('Resume checkpoint skill action mask version mismatch: '
                             f'{actual_mask_version!r} != {skill_action_mask_version!r}')
    for key,value in expected_policy.items():
        actual=obj.get(key,'legacy' if key=='policy_type' else None)
        if actual!=value:raise ValueError(f'Resume checkpoint {key} mismatch: {actual!r} != {value!r}')
    saved_config=obj.get('config')
    expected_config=asdict(cfg)
    if not isinstance(saved_config,dict):raise ValueError('Resume checkpoint env config mismatch')
    # Checkpoints written before reward v2 lack its fields: they were v1, i.e. the defaults.
    saved_config={**{k:v for k,v in REWARD_V2_DEFAULTS.items() if k not in saved_config},**saved_config}
    path_fields={'library_path','resource_path','storage_path'}
    config_matches=saved_config.keys()==expected_config.keys()
    if config_matches:
        for key,expected in expected_config.items():
            saved=saved_config[key]
            if key in path_fields and saved is not None and expected is not None:
                saved=os.path.normcase(os.path.normpath(saved))
                expected=os.path.normcase(os.path.normpath(expected))
            if saved!=expected:
                config_matches=False;break
    if not config_matches:raise ValueError('Resume checkpoint env config mismatch')
    try:
        steps=int(obj['steps']);updates=int(obj['updates'])
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('Resume checkpoint lacks valid steps/updates') from exc
    if not 0 <= steps < total_steps:raise ValueError('Resume checkpoint steps must satisfy 0 <= steps < total_steps')
    try:
        probe=(SkillActorCritic(obj['input_dim'],obj['actions'],obj['skills'],obj['width'])
               if policy_type=='skill' else ActorCritic(obj['input_dim'],obj['actions'],obj['width']))
        probe.load_state_dict(obj['model'])
        probe_optimizer=Adam(probe.parameters(),lr=3e-4)
        probe_optimizer.load_state_dict(obj['optimizer'])
        for param,state_item in probe_optimizer.state.items():
            for key,value in state_item.items():
                if key in ('exp_avg','exp_avg_sq','max_exp_avg_sq') and value.shape!=param.shape:
                    raise ValueError(f'Invalid optimizer {key} shape')
    except Exception as exc:raise ValueError(f'Cannot restore resume model/optimizer state: {exc}') from exc
    state=obj.get('training_state')
    if state is None or not all(k in state for k in ('episodes','wins','deaths','grazes')):
        if not resume_log:raise ValueError('Legacy checkpoint requires --resume-log with paired counters')
        try:
            rows=[json.loads(line) for line in pathlib.Path(resume_log).read_text(encoding='utf-8').splitlines() if line.strip()]
            row=rows[-1]
            if int(row['steps'])!=steps or int(row['updates'])!=updates:raise ValueError('Resume-log steps/updates do not match checkpoint')
            state={k:int(row[k]) for k in ('episodes','wins','deaths','grazes')}
        except ValueError:raise
        except Exception as exc:raise ValueError(f'Invalid --resume-log counters: {exc}') from exc
    else:
        state=dict(state)
    state['rng_reset']=not all(k in state for k in ('python_rng_state','numpy_rng_state','torch_rng_state'))
    return obj,state,steps,updates


def _restore_init_optimizer(optimizer, init, learning_rate):
    """M30 / E21: load the init checkpoint's Adam state into a freshly built optimizer (fail closed)."""
    obj=torch.load(init,map_location='cpu',weights_only=False)
    if 'optimizer' not in obj:raise ValueError('init checkpoint has no optimizer state')
    try:optimizer.load_state_dict(obj['optimizer'])
    except Exception as exc:raise ValueError(f'Cannot restore init optimizer state: {exc}') from exc
    for group in optimizer.param_groups:
        if abs(float(group['lr'])-float(learning_rate))>1e-15:
            raise ValueError(f"init optimizer lr {group['lr']} != learning_rate {learning_rate}")
        for param in group['params']:
            state=optimizer.state.get(param,{})
            if not state:raise ValueError('init optimizer state missing for a parameter')
            for key in ('exp_avg','exp_avg_sq'):
                if state[key].shape!=param.shape:raise ValueError(f'Invalid init optimizer {key} shape')


def load_model(checkpoint_path, device='cpu'):
    obj = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if obj.get('policy_type','legacy') != 'legacy':
        raise ValueError('load_model only accepts legacy checkpoints; use load_policy')
    model = ActorCritic(obj['input_dim'], obj['actions'], obj['width']).to(device)
    model.load_state_dict(obj['model'])
    model.eval()
    return model, obj


def load_policy(checkpoint_path, device='cpu'):
    obj=torch.load(checkpoint_path,map_location=device,weights_only=False)
    policy_type=obj.get('policy_type','legacy')
    if policy_type=='legacy':
        model=ActorCritic(obj['input_dim'],obj['actions'],obj['width']).to(device)
    elif policy_type=='skill':
        arch=obj.get('architecture')
        if arch not in (None,CoreSkillActorCritic.architecture):
            raise ValueError(f'Unsupported skill architecture: {arch}')
        cls=CoreSkillActorCritic if arch==CoreSkillActorCritic.architecture else SkillActorCritic
        model=cls(obj['input_dim'],obj['actions'],obj['skills'],obj['width']).to(device)
    else:
        raise ValueError(f"Unsupported checkpoint policy_type: {policy_type}")
    model.load_state_dict(obj['model'])
    model.eval()
    obj['policy_type']=policy_type
    return model,obj


def explained_variance(values, returns):
    """1 - Var(returns - values) / Var(returns); nan if Var(returns) == 0."""
    values=np.asarray(values,dtype=np.float64);returns=np.asarray(returns,dtype=np.float64)
    var=float(np.var(returns))
    return float('nan') if var==0 else float(1.0-np.var(returns-values)/var)


def optimize(model, optimizer, rollout, gamma=0.995, gae_lambda=0.95,
             epochs=4, batch_size=64, clip=0.2, vf_coef=0.5,
             entropy_coef=0.01, max_grad_norm=0.5, parent=None, kl_coefficient=0.0,
             critic_only=False, extra_stats=False, grad_telemetry=False, aux_loss_fn=None,
             policy_loss_coef=1.0):
    """PPO update. v2 options (all off by default): rollout['movement_masks'] (wall mask on
    the movement logits, as in the rollout), a frozen `parent` with `kl_coefficient` (KL(pi||
    pi_parent) on the movement head), and `critic_only` (value-head-only update; the shared
    base and both policy heads receive no gradient). grad_telemetry (QA-2, M18; report only, no
    behaviour change): per minibatch, the pre-clip gradient norms of the actor-only parameters
    (movement + skill heads), the critic-only parameters (value head, and critic_base for core),
    the shared remainder, the total, and the clip factor min(1, max_grad_norm / total).
    aux_loss_fn (M23 / E17, default None = unchanged): a callable aux_loss_fn(model) -> (loss tensor
    or None, stats dict) evaluated once per PPO minibatch (not when critic_only); its loss is added
    to the PPO loss before backward/clip. It must not consume the global numpy/torch RNG streams.
    policy_loss_coef (M29 / E19, default 1.0 = unchanged, bit-identical): weight of the clipped-surrogate
    actor term in the loss; 0.0 drops the term entirely (no 0 * term product, so no NaN can leak in from
    an extreme ratio). The reported 'policy_loss' stays the unweighted surrogate (report only)."""
    policy_loss_coef=float(policy_loss_coef)
    advantages, returns = gae(rollout['rewards'], rollout['values'],
        rollout['next_values'], rollout['terminated'], rollout['truncated'],
        gamma=gamma, lam=gae_lambda, discounts=rollout.get('discounts'))
    ev_before=explained_variance(rollout['values'],returns)
    device = next(model.parameters()).device
    x = torch.as_tensor(np.stack(rollout['states']), dtype=torch.float32, device=device)
    move_masks=(torch.as_tensor(rollout['movement_masks'],dtype=torch.bool,device=device)
                if 'movement_masks' in rollout else None)
    use_kl=parent is not None and kl_coefficient>0
    critic_params={id(q) for q in model.critic.parameters()}
    if hasattr(model,'critic_base'):critic_params|={id(q) for q in model.critic_base.parameters()}
    skill_policy=isinstance(model,SkillActorCritic)
    if skill_policy:
        actions=np.asarray(rollout['actions'],dtype=np.int64)
        a=torch.as_tensor(actions[:,0],dtype=torch.long,device=device)
        skill_a=torch.as_tensor(actions[:,1],dtype=torch.long,device=device)
        skill_masks=(torch.as_tensor(rollout['skill_masks'],dtype=torch.bool,device=device)
                     if 'skill_masks' in rollout else None)
    else:
        a = torch.as_tensor(rollout['actions'], dtype=torch.long, device=device)
    oldlog = torch.as_tensor(rollout['logprobs'], dtype=torch.float32, device=device)
    ret = torch.as_tensor(returns, dtype=torch.float32, device=device)
    adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    adv = (adv-adv.mean()) / (adv.std(unbiased=False)+1e-8)
    indices = np.arange(len(a))
    losses=[];kl_values=[];grad_rows=[];aux_rows=[]
    model.train()
    for _ in range(epochs):
        np.random.shuffle(indices)
        for begin in range(0,len(indices),batch_size):
            ix = indices[begin:begin+batch_size]
            if skill_policy:
                logits,skill_logits,value=model(x[ix])
                if move_masks is not None:
                    logits=apply_movement_mask(logits,move_masks[ix])
                (joint_logp,entropy_values,movement_entropy_values,
                 skill_entropy_values)=model.joint_logprob_entropy_components(
                    logits,skill_logits,a[ix],skill_a[ix],
                    skill_masks[ix] if skill_masks is not None else None)
                entropy=entropy_values.mean()
            else:
                logits, value = model(x[ix])
                if move_masks is not None:
                    logits=apply_movement_mask(logits,move_masks[ix])
                dist=Categorical(logits=logits)
                joint_logp=dist.log_prob(a[ix]);entropy=dist.entropy().mean()
            ratio = torch.exp(joint_logp-oldlog[ix])
            surrogate = torch.minimum(ratio*adv[ix], ratio.clamp(1-clip,1+clip)*adv[ix])
            actor_loss=-surrogate.mean()
            critic_loss=((value-ret[ix])**2).mean()
            kl_value=torch.zeros((),device=device)
            if use_kl:
                with torch.no_grad():
                    parent_logits=parent(x[ix])[0]
                    if move_masks is not None:
                        parent_logits=apply_movement_mask(parent_logits,move_masks[ix])
                kl_value=categorical_kl(logits,parent_logits).mean()
            if critic_only:
                loss=vf_coef*critic_loss
            else:
                if policy_loss_coef==1.0:
                    loss=actor_loss + vf_coef*critic_loss - entropy_coef*entropy + kl_coefficient*kl_value
                elif policy_loss_coef==0.0:
                    loss=vf_coef*critic_loss - entropy_coef*entropy + kl_coefficient*kl_value
                else:
                    loss=(policy_loss_coef*actor_loss + vf_coef*critic_loss - entropy_coef*entropy
                          + kl_coefficient*kl_value)
                if aux_loss_fn is not None:
                    aux_loss,aux_stats=aux_loss_fn(model)
                    if aux_loss is not None:
                        loss=loss+aux_loss
                    aux_rows.append(aux_stats)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if critic_only:
                for q in model.parameters():
                    if id(q) not in critic_params: q.grad=None
            if grad_telemetry:
                with torch.no_grad():
                    def _gn(ps):
                        g=[q.grad.detach().pow(2).sum() for q in ps if q.grad is not None]
                        return float(torch.stack(g).sum().sqrt()) if g else 0.0
                    actor_ids={id(q) for q in model.actor.parameters()}
                    if hasattr(model,'skill_actor'):actor_ids|={id(q) for q in model.skill_actor.parameters()}
                    if hasattr(model,'actor_base'):actor_ids|={id(q) for q in model.actor_base.parameters()}
                    ps=list(model.parameters())
                    tot=_gn(ps)
                    grad_rows.append((_gn([q for q in ps if id(q) in actor_ids]),
                                      _gn([q for q in ps if id(q) in critic_params]),
                                      _gn([q for q in ps if id(q) not in actor_ids and id(q) not in critic_params]),
                                      tot, min(1.0,max_grad_norm/(tot+1e-6))))
            nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm)
            optimizer.step()
            kl_values.append(float(kl_value.detach()))
            if skill_policy:
                losses.append((float(actor_loss.detach()),float(critic_loss.detach()),
                               float(entropy.detach()),
                               float(movement_entropy_values.mean().detach()),
                               float(skill_entropy_values.mean().detach())))
            else:
                losses.append((float(actor_loss.detach()),float(critic_loss.detach()),float(entropy.detach())))
    stats={'policy_loss':float(np.mean([v[0] for v in losses])),
           'value_loss':float(np.mean([v[1] for v in losses])),
           'entropy':float(np.mean([v[2] for v in losses]))}
    if skill_policy:
        stats['movement_entropy']=float(np.mean([v[3] for v in losses]))
        stats['skill_entropy']=float(np.mean([v[4] for v in losses]))
    if extra_stats or move_masks is not None or parent is not None or critic_only:
        stats.update({'explained_variance':ev_before,'kl_to_parent':float(np.mean(kl_values)),
                      'kl_coef':float(kl_coefficient),'critic_only':bool(critic_only)})
    if grad_telemetry and grad_rows:
        g=np.asarray(grad_rows,dtype=np.float64)
        stats['grad_telemetry']={'minibatches':len(grad_rows),
            'actor_norm_mean':float(g[:,0].mean()),'critic_norm_mean':float(g[:,1].mean()),
            'shared_norm_mean':float(g[:,2].mean()),'total_norm_mean':float(g[:,3].mean()),
            'total_norm_max':float(g[:,3].max()),'clip_factor_mean':float(g[:,4].mean()),
            'clip_factor_min':float(g[:,4].min()),'clipped_share':float((g[:,4]<1.0).mean())}
    if aux_loss_fn is not None and aux_rows:
        stats['aux']=_aux_summary(aux_rows)
    return stats


def _aux_summary(rows):
    """Per-update aux summary: 'n' and keys starting with 'excluded' are summed; other numeric keys are
    means weighted by each minibatch's 'n' (rows with n = 0 carry no weight)."""
    out={'minibatches':len(rows),'n':int(sum(int(r.get('n',0)) for r in rows))}
    for key in sorted({k for r in rows for k in r if k!='n'}):
        if key.startswith('excluded'):
            out[key]=int(sum(int(r.get(key,0)) for r in rows));continue
        vals=[(float(r[key]),float(r.get('n',0))) for r in rows if r.get(key) is not None]
        tw=sum(w for _,w in vals)
        out[key]=(sum(v*w for v,w in vals)/tw) if tw else None
    return out


def train(cfg:EnvConfig, *, outfile='results/ppo_taisei_native.pt',
          total_steps=100000, rollout_steps=512, learning_rate=3e-4,
          seed=42, device='cpu', gamma=0.995, lam=0.95,
          init=None, resume=None, resume_log=None, log_path=None, policy_type='legacy',
          skill_action_mask=False, entropy_coef=0.01, movement_mask=False, kl_anchor=None,
          critic_warmup=0, force_skill_none=False, game_seed_base=None, critic_warmup_extend=None,
          architecture='shared', action_repeat=1, frame_budget=None, grad_telemetry=False,
          legacy_stale_mask_obs=False, mask_telemetry=False, aux_loss_fn=None, after_update=None,
          policy_loss_coef=1.0, init_optimizer=False, game_seed_block=None):
    """v2 options (brief M10), all off by default so v1 runs are unchanged:
    entropy_coef (PPO entropy bonus, default 0.01 as before); movement_mask (wall mask on the
    movement logits in rollout and update); kl_anchor=(start, end) with init (KL(pi||pi_parent)
    on the movement head, parent frozen, coefficient decayed linearly over the post-warm-up
    decisions); critic_warmup (first N decisions update the value head only, policy frozen);
    force_skill_none (skill head masked to NONE in rollout and update); game_seed_base (episode
    k resets with game seed base + k mod 1000, independent of the torch seed).
    critic_warmup_extend=(threshold, extra) (brief -e fallback, off by default): at the first
    rollout that would end the warm-up, compute the critic's explained variance on that rollout
    (values from the warm-up critic); if it is below `threshold`, extend the warm-up AND the total
    budget by `extra` decisions once (that rollout is still critic-only) and log the event.
    action_repeat=k (M18 / E15, default 1 = the unchanged per-frame path): one decision holds its
    action for k one-frame env steps (repeat_step; early stop at a terminal/truncation), with
    decision reward sum_i gamma**i r_i and decision discount gamma**frames_held fed to GAE
    (gamma = the per-frame discount, equal to the reward-v2 shaping gamma). The wall mask is
    evaluated at the decision state. rollout_steps and total_steps count decisions;
    frame_budget (k > 1 only) stops training once that many env frames have been used (the
    decision that crosses it is completed). grad_telemetry (QA-2) adds per-update pre-clip
    actor/critic grad norms and the clip factor to the log rows (report only).
    legacy_stale_mask_obs (W-1, supervisor Cycle 8): before this fix the rollout loop never set
    obs = next_obs, so the wall mask (and a non-forced skill mask) was computed on the run's first
    reset observation at every step, i.e. effectively off during training. The default now tracks
    the current observation. True reproduces the pre-fix behaviour bit-for-bit; the committed
    E11 v2 / E12 / E14 / E15 drivers pass it so their evidence stays reproducible.
    mask_telemetry (M22, report only, needs movement_mask): adds 'train_mask_activity' to each log
    row = decisions in the rollout and how many of them had >= 1 movement action removed by the
    wall mask actually applied at that decision (the training-time mask activity). Off by default,
    so committed log rows are unchanged.
    aux_loss_fn / after_update (M23 / E17, default None = unchanged): aux_loss_fn is passed to
    optimize() (an auxiliary loss added on every non-critic-only PPO minibatch); after_update(info)
    is called after each rollout's update, before its log row and checkpoint are written, with info
    = {steps, updates, rollout_start, critic_only, critic_warmup, total_steps, batch, model}; a
    returned dict is merged into the log row under 'after_update'.
    policy_loss_coef (M29 / E19, default 1.0 = unchanged): passed to optimize() only when != 1.0, so
    default runs call optimize() exactly as before.
    init_optimizer (M30 / E21, default False = unchanged): with init, also restore the Adam state
    (moments and step counts) saved in the init checkpoint, so a committed run is continued with its
    own optimizer instead of a fresh Adam. Fails closed on a missing/mismatched state or a learning
    rate different from learning_rate. Not allowed with resume.
    game_seed_block (M55 / E25, default None = unchanged): (lo, hi) training-seed block other than
    47000-47999 for game_seed_base; requires lo <= game_seed_base and game_seed_base + 999 <= hi (the
    1000-seed cycle stays inside the block), no resume, and a block disjoint from the dev evaluation
    seeds 42152-42167 and the sealed seeds 43000-43099."""
    if init_optimizer and (not init or resume):
        raise ValueError('init_optimizer requires init (and no resume)')
    if mask_telemetry and not movement_mask:
        raise ValueError('mask_telemetry requires movement_mask')
    action_repeat=int(action_repeat)
    if action_repeat<1:
        raise ValueError('action_repeat must be >= 1')
    if action_repeat!=1 and (cfg.frames_per_action!=1 or resume or critic_warmup_extend is not None):
        raise ValueError('action_repeat needs one-frame env steps, no resume, no warm-up extension')
    if frame_budget is not None and action_repeat==1:
        raise ValueError('frame_budget is for action_repeat > 1 (k = 1 counts frames as decisions)')
    if cfg.reward_version=='v2' and abs(float(cfg.shaping_gamma)-float(gamma))>1e-12:
        raise ValueError('reward v2 shaping_gamma must equal the learner gamma')
    if kl_anchor is not None and not init:
        raise ValueError('--kl-anchor requires --init-from (the frozen parent)')
    if critic_warmup<0 or critic_warmup>=total_steps:
        raise ValueError('critic_warmup must satisfy 0 <= N < total_steps')
    if force_skill_none and policy_type!='skill':
        raise ValueError('force_skill_none requires the skill policy')
    if game_seed_block is None:
        if game_seed_base is not None and (resume or not 47000 <= int(game_seed_base) <= 47999):
            raise ValueError('game_seed_base must be a training seed 47000-47999 (no resume)')
    else:
        lo_b,hi_b=int(game_seed_block[0]),int(game_seed_block[1])
        if (game_seed_base is None or resume or not lo_b<=int(game_seed_base)<=hi_b-999
                or not (hi_b<42152 or lo_b>42167) or not (hi_b<43000 or lo_b>43099)):
            raise ValueError('game_seed_block: base + 999 must lie inside a block disjoint from dev/sealed seeds (no resume)')
    reset_seed=(lambda k: game_seed(game_seed_base,k)) if game_seed_base is not None else (lambda k: seed+k)
    if skill_action_mask and policy_type != 'skill':
        raise ValueError('--skill-action-mask requires --policy-type skill')
    skill_mask_version=SKILL_ACTION_MASK_VERSION if skill_action_mask else None
    if init and resume:raise ValueError('--init and --resume are mutually exclusive')
    if resume:
        if log_path is not None:
            checkpoint_path=pathlib.Path(outfile).resolve()
            log_file_path=pathlib.Path(log_path).resolve()
            if os.path.normcase(str(checkpoint_path))==os.path.normcase(str(log_file_path)):
                raise ValueError('Resume log/checkpoint output path collision')
        if pathlib.Path(outfile).exists():raise ValueError(f'Resume output checkpoint already exists: {outfile}')
        if log_path and pathlib.Path(log_path).exists():raise ValueError(f'Resume output log already exists: {log_path}')
        resume_obj,resume_state,steps,updates=_resume_checkpoint(
            resume,cfg,policy_type,total_steps,resume_log,skill_mask_version)
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    else:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if cfg.frames_per_action < 1:
        raise ValueError('frames_per_action must be >=1')
    # gamma is per *action*, not per internal physics frame.
    if cfg.frames_per_action != 1:
        print('WARNING: gamma is discounted per action, not per simulation frame')
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=seed + resume_state['episodes'] if resume else reset_seed(0))
        feature_fn=skill_features if policy_type=='skill' else features
        if policy_type not in ('legacy','skill'):raise ValueError('policy_type must be legacy or skill')
        x = feature_fn(obs)
        if architecture not in ('shared','core'):raise ValueError("architecture must be 'shared' or 'core'")
        if architecture=='core' and (policy_type!='skill' or init or resume):
            raise ValueError('architecture core (M15) needs policy_type skill and a fresh start')
        model = ((CoreSkillActorCritic(len(x)) if architecture=='core' else SkillActorCritic(len(x)))
                 if policy_type=='skill' else ActorCritic(len(x))).to(device)
        if resume:
            if len(x)!=resume_obj['input_dim']:raise ValueError('Checkpoint observation dimension mismatch')
            model.load_state_dict(resume_obj['model'])
        elif init:
            existing, meta = load_policy(init, device)
            if meta['policy_type']!=policy_type:raise ValueError('Checkpoint policy type mismatch')
            if meta['input_dim']!=len(x):raise ValueError('Checkpoint observation dimension mismatch')
            model.load_state_dict(existing.state_dict())
        parent=None
        if kl_anchor is not None:
            parent,_=load_policy(init,device)
            for q in parent.parameters(): q.requires_grad_(False)
            parent.eval()
        optimizer=Adam(model.parameters(),lr=learning_rate)
        if init_optimizer:
            _restore_init_optimizer(optimizer,init,learning_rate)
        if resume:
            try:optimizer.load_state_dict(resume_obj['optimizer'])
            except Exception as exc:raise ValueError(f'Cannot restore resume optimizer state: {exc}') from exc
            for param_group in optimizer.param_groups:
                for param in param_group['params']:
                    state=optimizer.state.get(param,{})
                    for key,value in state.items():
                        if torch.is_tensor(value):state[key]=value.to(device)
            if resume_state['rng_reset']:
                torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
            else:
                try:
                    random.setstate(resume_state['python_rng_state'])
                    np.random.set_state(resume_state['numpy_rng_state'])
                    torch.set_rng_state(resume_state['torch_rng_state'].cpu())
                except Exception as exc:raise ValueError(f'Invalid checkpoint RNG state: {exc}') from exc
            episodes,wins,deaths,grazes=(int(resume_state[k]) for k in ('episodes','wins','deaths','grazes'))
            boundary={'event':'resume_boundary','steps':steps,'updates':updates,
                      'episodes':episodes,'fresh_episode':True,'discarded_partial_episode':True,
                      'rng_reset':resume_state['rng_reset']}
            print(json.dumps(boundary),flush=True)
        else:
            steps=0;updates=0;episodes=0;wins=0;deaths=0;grazes=0
        episode_alive=0;extended_warmup=False;frames=0
        while steps<total_steps and (frame_budget is None or frames<frame_budget):
            b={key:[] for key in ('states','actions','logprobs','values',
                                  'next_values','rewards','terminated','truncated')}
            if skill_action_mask or force_skill_none: b['skill_masks']=[]
            if movement_mask: b['movement_masks']=[]
            if action_repeat!=1: b['discounts']=[]
            rollout_start=steps;components={};finished_alive=[];mask_active=0
            for _ in range(min(rollout_steps,total_steps-steps)):
                if frame_budget is not None and frames>=frame_budget:
                    break
                current_move_mask=movement_action_mask(obs) if movement_mask else None
                if current_move_mask is not None and not any(current_move_mask):
                    raise RuntimeError('movement mask left no valid action')
                if mask_telemetry and not all(current_move_mask):
                    mask_active+=1
                with torch.no_grad():
                    if policy_type=='skill':
                        logits,skill_logits,value=model(torch.as_tensor(x,dtype=torch.float32,device=device).unsqueeze(0))
                        if current_move_mask is not None:
                            logits=apply_movement_mask(logits,[current_move_mask])
                        current_mask=_skill_action_mask_for_obs(obs) if skill_action_mask else None
                        if force_skill_none:
                            current_mask=[True,False,False]
                        if current_mask is not None:
                            skill_logits=apply_skill_action_mask(skill_logits,[current_mask])
                        move_dist=Categorical(logits=logits);skill_dist=Categorical(logits=skill_logits)
                        action=move_dist.sample();skill=skill_dist.sample()
                        log_prob=move_dist.log_prob(action)+skill_dist.log_prob(skill)
                    else:
                        logits, value = model(torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0))
                        if current_move_mask is not None:
                            logits=apply_movement_mask(logits,[current_move_mask])
                        dist=Categorical(logits=logits);action=dist.sample();log_prob=dist.log_prob(action)
                env_action=(int(action.item()),int(skill.item())) if policy_type=='skill' else int(action.item())
                if action_repeat==1:
                    next_obs, reward, term, trunc, info = env.step(env_action)
                    step_infos=None
                else:
                    (next_obs,reward,term,trunc,info,held,step_infos,
                     held_alive)=repeat_step(env,env_action,action_repeat,gamma)
                    b['discounts'].append(gamma**held);frames+=held
                next_x=feature_fn(next_obs)
                with torch.no_grad():
                    next_output=model(torch.as_tensor(next_x,dtype=torch.float32,device=device).unsqueeze(0))
                    next_value=next_output[2] if policy_type=='skill' else next_output[1]
                b['states'].append(x.copy());b['actions'].append(
                    [int(action.item()),int(skill.item())] if policy_type=='skill' else int(action.item()))
                if skill_action_mask or force_skill_none: b['skill_masks'].append(current_mask)
                if movement_mask: b['movement_masks'].append(current_move_mask)
                for step_info in (step_infos if step_infos is not None else (info,)):
                    for k,v in (step_info.get('reward_components') or {}).items():
                        if k not in ('reward_scale','phi_s','phi_next'):
                            components[k]=components.get(k,0.0)+float(v)
                episode_alive+=(int(bool(next_obs['skill_state'][0])) if step_infos is None else held_alive)
                b['logprobs'].append(float(log_prob.item()))
                b['values'].append(float(value.item()))
                b['next_values'].append(float(next_value.item()))
                b['rewards'].append(float(reward))
                b['terminated'].append(bool(term));b['truncated'].append(bool(trunc))
                steps+=1
                for step_info in (step_infos if step_infos is not None else (info,)):
                    deaths+=int(step_info.get('death_delta',0)); grazes+=int(step_info.get('graze_delta',0))
                if term or trunc:
                    episodes+=1;wins+=int(info['won'])
                    finished_alive.append(episode_alive);episode_alive=0
                    next_obs, _=env.reset(seed=reset_seed(episodes))
                    next_x=feature_fn(next_obs)
                x=next_x
                if not legacy_stale_mask_obs:
                    obs=next_obs
            critic_only=rollout_start<critic_warmup
            warmup_event=None
            if (critic_warmup_extend is not None and critic_warmup and not critic_only
                    and not extended_warmup):
                extended_warmup=True
                _adv,_ret=gae(b['rewards'],b['values'],b['next_values'],b['terminated'],b['truncated'],
                              gamma=gamma,lam=lam)
                ev_end=explained_variance(b['values'],_ret)
                warmup_event={'event':'critic_warmup_check','explained_variance_after_warmup':ev_end,
                              'threshold':float(critic_warmup_extend[0]),'extended':False}
                if not ev_end>=float(critic_warmup_extend[0]):
                    critic_warmup+=int(critic_warmup_extend[1]);total_steps+=int(critic_warmup_extend[1])
                    critic_only=True
                    warmup_event.update({'extended':True,'critic_warmup':critic_warmup,
                                         'total_steps':total_steps})
            coef=0.0
            if parent is not None and not critic_only:
                coef=kl_coef(kl_anchor[0],kl_anchor[1],
                             (rollout_start-critic_warmup)/max(1,total_steps-critic_warmup))
            v2_opts=bool(movement_mask or parent is not None or critic_warmup or force_skill_none
                         or cfg.reward_version=='v2')
            stats=(optimize(model, optimizer, b, gamma=gamma, gae_lambda=lam,
                            entropy_coef=entropy_coef, parent=parent, kl_coefficient=coef,
                            critic_only=critic_only, extra_stats=v2_opts,
                            **({'grad_telemetry':True} if grad_telemetry else {}),
                            **({'aux_loss_fn':aux_loss_fn} if aux_loss_fn is not None else {}),
                            **({'policy_loss_coef':policy_loss_coef} if policy_loss_coef!=1.0 else {}))
                   if (v2_opts or entropy_coef!=0.01 or grad_telemetry or aux_loss_fn is not None
                       or policy_loss_coef!=1.0) else
                   optimize(model, optimizer, b, gamma=gamma, gae_lambda=lam))
            if isinstance(model,CoreSkillActorCritic):
                model.obs_norm.update(np.stack(b['states']))  # after the update: see RunningObsNorm
            updates+=1
            row={'updates':updates,'steps':steps,'episodes':episodes,'wins':wins,
                 'deaths':deaths,'grazes':grazes,**stats}
            if after_update is not None:
                hook=after_update({'steps':steps,'updates':updates,'rollout_start':rollout_start,
                                   'critic_only':bool(critic_only),'critic_warmup':critic_warmup,
                                   'total_steps':total_steps,'batch':b,'model':model})
                if hook:
                    row['after_update']=hook
            if warmup_event is not None:row['critic_warmup_check']=warmup_event
            if mask_telemetry:
                row['train_mask_activity']={'decisions':steps-rollout_start,'mask_removed_any':mask_active}
            if action_repeat!=1:row.update({'action_repeat':action_repeat,'frames':frames})
            if v2_opts:
                row.update({'reward_version':cfg.reward_version,'reward_components':components,
                            'finished_episode_alive_frames':finished_alive,
                            'mean_finished_episode_alive_frames':(float(np.mean(finished_alive))
                                                                  if finished_alive else None),
                            'movement_mask':WALL_MASK_VERSION if movement_mask else None})
            if resume and updates==resume_obj['updates']+1:
                row.update({'event':'resume_boundary','fresh_episode':True,
                            'discarded_partial_episode':True,'rng_reset':resume_state['rng_reset']})
            print(json.dumps(row),flush=True)
            if log_path:
                pathlib.Path(log_path).parent.mkdir(parents=True,exist_ok=True)
                with open(log_path,'a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            state={'episodes':episodes,'wins':wins,'deaths':deaths,'grazes':grazes}
            if resume and resume_state['rng_reset']:state['rng_reset']=True
            checkpoint(model,optimizer,outfile,cfg,updates,steps,training_state=state,
                       skill_action_mask_version=skill_mask_version)
    return outfile


def mean_alive_frames(reports):
    """Mean per-episode alive frames, or None if any count is unknown."""
    if not reports or any(row.get('alive_frames') is None for row in reports):
        return None
    return sum(row['alive_frames'] for row in reports) / len(reports)


def _nearest_projectile_trace(obs):
    """Decode closest-approach-sorted observation rows into pixel geometry."""
    player = obs.get('player', ())
    if len(player) < 4:
        return None
    player_vx, player_vy = float(player[2]) * 20.0, float(player[3]) * 20.0
    candidates = []
    for bullet in obs.get('bullets', ()):
        if len(bullet) < 7 or float(bullet[6]) != 1.0:
            continue
        dx, dy = float(bullet[0]) * 480.0, float(bullet[1]) * 560.0
        vx = float(bullet[2]) * 20.0 - player_vx
        vy = float(bullet[3]) * 20.0 - player_vy
        speed_squared = vx * vx + vy * vy
        time_to_closest = (min(30.0, max(0.0, -(dx * vx + dy * vy) / speed_squared))
                           if speed_squared > 1e-9 else 0.0)
        current_separation = math.hypot(dx, dy)
        closest_separation = math.hypot(dx + vx * time_to_closest,
                                        dy + vy * time_to_closest)
        candidates.append((closest_separation, current_separation, time_to_closest,
                           float(bullet[4]) * 30.0, float(bullet[5]) * 30.0))
    if not candidates:
        return None
    closest, current, time_to_closest, width, height = min(candidates,
                                                           key=lambda item: item[:2])
    return {
        'current_separation_px': current,
        'predicted_closest_separation_px': closest,
        'time_to_closest_frames': time_to_closest,
        'collision_width_px': width,
        'collision_height_px': height,
    }


def _nearest_laser_trace(obs):
    """Nearest active laser point sample (env sorts by distance); point, not segment."""
    for q in obs.get('lasers', ()):
        if len(q) >= 4 and float(q[3]) == 1.0:
            dx, dy = float(q[0]) * 480.0, float(q[1]) * 560.0
            return {'current_separation_px': math.hypot(dx, dy),
                    'dx_px': dx, 'dy_px': dy, 'half_width_px': float(q[2]) * 30.0}
    return None


def _laser_geometry_status(obs):
    if _nearest_laser_trace(obs) is not None:
        return 'point_samples'
    if int(obs.get('laser_count', 0)) == 0:
        return 'absent'
    return None  # lasers counted but no active point sample: unmeasured


def evaluate(cfg:EnvConfig, checkpoint_path, episodes=20,seed=90000,
             sampled=False, device='cpu', planner=None, trace_callback=None,
             sampling_seed=None, force_skill_none=False, movement_guard=None,
             movement_mask=False, trace_scores=False, action_repeat=1, trace_unmasked_argmax=False):
    """Evaluate episodes; frames is elapsed, alive_frames counts alive one-frame
    post-action native states (reset excluded). For action strides >1, exact
    intermediate alive frames are unavailable, so alive_frames is None.
    action_repeat=k (M18, default 1 = unchanged): the policy/planner decides on every k-th
    one-frame step (decision state = the pre-step state of that frame, where the wall mask is
    evaluated) and the same action is held for the next k-1 one-frame steps; an episode end
    inside the hold ends it early. Trace rows stay per frame and gain decision_index and
    repeat_index. trace_unmasked_argmax (QA-5, report only) adds the movement argmax before the
    wall mask and whether the mask changed it (skill policies).
    """
    if int(action_repeat)<1:
        raise ValueError('action_repeat must be >= 1')
    if action_repeat!=1 and cfg.frames_per_action!=1:
        raise ValueError('action_repeat needs one-frame env steps (frames_per_action = 1)')
    if sampling_seed is not None and (not sampled or planner is not None):
        raise ValueError('sampling_seed requires sampled PPO evaluation')
    model=None
    policy_meta={}
    if not planner:
        model,policy_meta=load_policy(checkpoint_path,device)
    if sampling_seed is not None:
        # Model construction/loading consumes Torch RNG; reseed only after load.
        torch.manual_seed(sampling_seed)
    policy_type='legacy' if planner else ('skill' if isinstance(model,SkillActorCritic) else 'legacy')
    feature_fn=skill_features if policy_type=='skill' else features
    if force_skill_none and policy_type != 'skill':
        raise ValueError('force_skill_none requires a native SkillActorCritic checkpoint')
    if movement_guard is not None and (not force_skill_none or not callable(movement_guard)):
        raise ValueError('experimental movement_guard requires a callable and force_skill_none=True')
    if movement_mask and planner is not None:
        raise ValueError('movement_mask applies to PPO checkpoints only')
    score_fn=None
    if trace_scores:
        from .env import _default_score_fn
        score_fn=_default_score_fn()
    reports=[]
    with TaiseiEnv(cfg) as env:
        for e in range(episodes):
            obs,_=env.reset(seed=seed+e)
            first=obs;total_reward=0; boss_damage=0.0
            alive_frames=0 if cfg.frames_per_action == 1 else None
            skill_events=[];bomb_attempts=0;bomb_uses_confirmed=0
            special_attempts=0;special_activations=0
            surge_active_frames=0 if cfg.frames_per_action == 1 else None
            action_index=0
            movement_guard_corrections=0
            hold_left=0;repeat_index=0;decision_index=-1;raw_move_argmax=None;mask_intervened=None
            while True:
                if hold_left==0:
                    x=feature_fn(obs)
                    move_entropy=move_max_probability=move_argmax=None
                    skill_entropy=skill_max_probability=skill_argmax=None
                    if planner:
                        action=planner(obs)
                    else:
                        with torch.no_grad():
                            out=model(torch.as_tensor(x,dtype=torch.float32,device=device).unsqueeze(0))
                            if policy_type=='skill':
                                logits,skill_logits,_=out
                                if trace_unmasked_argmax:
                                    raw_move_argmax=int(logits.argmax(dim=1).item())
                                    mask_intervened=(bool(movement_mask) and
                                                     not movement_action_mask(obs)[raw_move_argmax])
                                if movement_mask:
                                    logits=apply_movement_mask(logits,[movement_action_mask(obs)])
                                version=policy_meta.get('skill_action_mask_version')
                                if version not in (None,SKILL_ACTION_MASK_VERSION):
                                    raise ValueError(f'Unsupported skill action mask version: {version}')
                                if version==SKILL_ACTION_MASK_VERSION:
                                    skill_logits=apply_skill_action_mask(skill_logits,[_skill_action_mask_for_obs(obs)])
                                if trace_callback is not None:
                                    move_dist=Categorical(logits=logits)
                                    skill_dist=Categorical(logits=skill_logits)
                                    move_entropy=float(move_dist.entropy().item())
                                    move_max_probability=float(move_dist.probs.max(dim=1).values.item())
                                    move_argmax=int(logits.argmax(dim=1).item())
                                    skill_entropy=float(skill_dist.entropy().item())
                                    skill_max_probability=float(skill_dist.probs.max(dim=1).values.item())
                                    skill_argmax=int(skill_logits.argmax(dim=1).item())
                                move=int(Categorical(logits=logits).sample().item()) if sampled else int(logits.argmax(dim=1).item())
                                skill=(0 if force_skill_none else
                                       (int(Categorical(logits=skill_logits).sample().item()) if sampled
                                        else int(skill_logits.argmax(dim=1).item())))
                                action=(move,skill)
                            else:
                                logits,_=out
                                if movement_mask:
                                    logits=apply_movement_mask(logits,[movement_action_mask(obs)])
                                if trace_callback is not None:
                                    move_dist=Categorical(logits=logits)
                                    move_entropy=float(move_dist.entropy().item())
                                    move_max_probability=float(move_dist.probs.max(dim=1).values.item())
                                    move_argmax=int(logits.argmax(dim=1).item())
                                action=int(Categorical(logits=logits).sample().item()) if sampled else int(logits.argmax(dim=1).item())
                    pre_guard_movement=int(action[0] if isinstance(action,(tuple,list)) else action)
                    veto_applied=False
                    if movement_guard is not None:
                        guarded_move=movement_guard(obs,pre_guard_movement)
                        if isinstance(guarded_move,bool) or not isinstance(guarded_move,int) or not 0 <= guarded_move < 18:
                            raise ValueError('Movement guard must return int action 0..17')
                        veto_applied=(guarded_move!=pre_guard_movement)
                        movement_guard_corrections+=int(veto_applied)
                        action=(guarded_move,0)
                    hold_left=action_repeat-1;repeat_index=0;decision_index+=1
                else:
                    hold_left-=1;repeat_index+=1  # action repeat (M18): hold the decision
                pre_state=None
                if trace_callback is not None:
                    player=obs.get('player', [])
                    move_action=int(action[0] if isinstance(action,(tuple,list)) else action)
                    skill_action=(int(action[1]) if policy_type=='skill' and
                                  isinstance(action,(tuple,list)) else None)
                    pre_state={
                        'logical_frame':int(obs.get('logical_frame',0)),
                        'player_x':float(player[0]) if len(player)>0 else None,
                        'player_y':float(player[1]) if len(player)>1 else None,
                        'alive':bool(obs.get('skill_state',[False])[0]),
                        # None = unknown (never silently vulnerable); see survival_dodge_audit v2.
                        'invulnerable':bool(player[7]) if len(player)>7 else None,
                        'deaths':int(obs.get('deaths',0)),
                        'projectile_count':int(obs.get('projectile_count',0)),
                        'laser_count':int(obs.get('laser_count',0)),
                        'nearest_projectile':_nearest_projectile_trace(obs),
                        'nearest_laser_point':_nearest_laser_trace(obs),
                        'laser_geometry_status':_laser_geometry_status(obs),
                    }
                    if score_fn is not None:
                        pre_state['risk_scores']=[round(float(v),4) for v in score_fn(obs)]
                obs,reward,term,trunc,info=env.step(action)
                if trace_callback is not None:
                    trace_callback({
                        'seed':seed+e,'episode_index':e,'action_index':action_index,
                        'pre':pre_state,'movement_action':move_action,'skill_action':skill_action,
                        'movement_before_guard':pre_guard_movement,'movement_guard_applied':veto_applied,
                        'movement_argmax':move_argmax,'movement_entropy':move_entropy,
                        'movement_max_probability':move_max_probability,
                        'skill_argmax':skill_argmax,'skill_entropy':skill_entropy,
                        'skill_max_probability':skill_max_probability,
                        **({'decision_index':decision_index,'repeat_index':repeat_index}
                           if action_repeat!=1 else {}),
                        **({'movement_argmax_unmasked':raw_move_argmax,'mask_intervened':mask_intervened}
                           if trace_unmasked_argmax else {}),
                        'post':{
                            'logical_frame':int(info.get('logical_frame_after',obs.get('logical_frame',0))),
                            'alive':bool(info.get('player_alive_after',obs.get('skill_state',[False])[0])),
                            'deaths':int(obs.get('deaths',0)),
                            'player_x':float(obs.get('player',[None])[0]),
                            'player_y':float(obs.get('player',[None,None])[1]),
                            'boss_damage':float(info.get('boss_damage',0.0)),
                        },
                    })
                action_index+=1
                total_reward+=reward
                if alive_frames is not None:
                    # Count resulting native alive-state samples: reset is excluded,
                    # each one-frame action contributes exactly 0 or 1 alive frame.
                    alive_frames+=int(bool(obs['skill_state'][0]))
                requested=int(info.get('requested_skill',0))
                used_delta=int(info.get('bombs_used_delta',0))
                bomb_transition=(info.get('bomb_active_before') is not None and
                    info.get('bomb_active_after') is not None and
                    info['bomb_active_before'] != info['bomb_active_after'])
                surge_transition=(info.get('power_surge_active_before') is not None and
                    info.get('power_surge_active_after') is not None and
                    info['power_surge_active_before'] != info['power_surge_active_after'])
                if requested or used_delta or bomb_transition or surge_transition:
                    skill_events.append({
                        'logical_frame':int(info.get('logical_frame_after',obs.get('logical_frame',0))),
                        'logical_frame_before':info.get('logical_frame_before'),
                        'logical_frame_after':info.get('logical_frame_after'),
                        'requested_skill':requested,
                        'player_alive_before':info.get('player_alive_before'),
                        'player_alive_after':info.get('player_alive_after'),
                        'bombs_before':info.get('bombs_before'),
                        'bombs_after':info.get('bombs_after'),
                        'bombs_used_before':info.get('bombs_used_before'),
                        'bombs_used_after':info.get('bombs_used_after'),
                        'bombs_used_delta':used_delta,
                        'bomb_use_confirmed':used_delta > 0,
                        'bomb_active_transition':[info.get('bomb_active_before'),info.get('bomb_active_after')],
                        'power_surge_active_transition':[info.get('power_surge_active_before'),
                            info.get('power_surge_active_after')],
                        'power_surge_positive_transition':[info.get('power_surge_positive_before'),
                            info.get('power_surge_positive_after')],
                        'power_surge_negative_transition':[info.get('power_surge_negative_before'),
                            info.get('power_surge_negative_after')],
                    })
                bomb_attempts += int(requested == 1)
                special_attempts += int(requested == 2)
                bomb_uses_confirmed += max(0,used_delta)
                special_activations += int(
                    info.get('power_surge_active_before') == 0 and
                    info.get('power_surge_active_after') == 1)
                if surge_active_frames is not None and info.get('logical_frame_after') is not None:
                    if (int(info['logical_frame_after'])-int(info.get('logical_frame_before',0)) == 1
                            and bool(info.get('power_surge_active_after',0))):
                        surge_active_frames += 1
                boss_damage+=max(0.0,float(info.get('boss_damage',0.0)))
                if term or trunc:
                    reports.append({'seed':seed+e,'won':bool(info['won']),'cleared':bool(term and info['won']),
                        'frames':info['frames'],'alive_frames':alive_frames,
                        'boss_damage':boss_damage,
                        'graze':obs['graze']-first['graze'],'deaths':obs['deaths']-first['deaths'],
                        'score':int(obs.get('score',0)),
                        'point_item_value':int(obs.get('point_item_value',0)),
                        'bombs_used':int(obs.get('bombs_used',0)),
                        'logical_frame':int(obs.get('logical_frame',info['frames'])),
                        'skill_events':skill_events,'bomb_attempts':bomb_attempts,
                        'bomb_uses_confirmed':bomb_uses_confirmed,
                        'special_attempts':special_attempts,
                        'special_activations':special_activations,
                        'surge_active_frames':surge_active_frames,
                        'reward':round(total_reward,3),'terminated':term,'truncated':trunc,
                        'movement_only_ablation':bool(force_skill_none),
                        'movement_guard_enabled':movement_guard is not None,
                        'movement_guard_corrections':movement_guard_corrections,
                        'movement_mask':WALL_MASK_VERSION if movement_mask else None,
                        **({'action_repeat':int(action_repeat),'decisions':decision_index+1}
                           if action_repeat!=1 else {}),
                        'digest':info['digest']});break
    return reports
