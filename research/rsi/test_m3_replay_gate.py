"""Source checks for committed M3 replay/render evidence (no simulator, no renderer)."""
import gzip
import hashlib
import json
import struct
import unittest
from pathlib import Path

EV = Path(__file__).resolve().parent / 'evidence' / 'm3_replay_render_20261129'
ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@unittest.skipUnless(EV.is_dir(), 'committed M3 evidence absent')
class M3EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.m = json.loads((EV / 'manifest.json').read_text())

    def test_manifest_checksums(self):
        for line in (EV / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            self.assertEqual(sha(EV / name), digest, name)

    def test_replays_nontrivial_and_traces_match_t66(self):
        for pol, p in self.m['policies'].items():
            self.assertGreater((EV / f'{pol}.tsr').stat().st_size, 44)
            self.assertEqual(sha(EV / f'{pol}.tsr'), p['tsr_sha256'])
            rows = [json.loads(l) for l in gzip.open(EV / f'{pol}.trace.jsonl.gz', 'rt')]
            self.assertEqual(sum(r['alive'] for r in rows), p['expected_alive_t66'])
            self.assertEqual(rows[-1]['deaths'], 3)
            self.assertTrue(p['verify_official']['pass'])
            self.assertTrue(p['correspondence']['episode_length_frames']['consistent'])
            self.assertIn('unknown', p['correspondence']['first_hit_frame']['replay'])
            self.assertGreaterEqual(len(p['frames_committed']), 5)

    def test_tampered_replay_differs_in_exactly_one_event(self):
        try:
            from backports import zstd
        except ImportError:
            try:
                from compression import zstd
            except ImportError:
                self.skipTest('zstd module unavailable')

        def events(path):
            d = (EV / path).read_bytes()
            off = [i for i in range(len(d) - 3) if d[i:i + 4] == ZSTD_MAGIC][-1]
            raw = zstd.ZstdDecompressor().decompress(d[off:])
            return [struct.unpack_from('<IBH', raw, k * 7) for k in range(len(raw) // 7)]
        a, b = events('e7_dagger_seed48700.tsr'), events('e7_tampered_event.tsr')
        self.assertEqual(len(a), len(b))
        diff = [k for k in range(len(a)) if a[k] != b[k]]
        self.assertEqual(len(diff), 1)
        self.assertFalse(self.m['negative_controls']['tampered_input_event']['returncode'] == 0)


if __name__ == '__main__':
    unittest.main()
