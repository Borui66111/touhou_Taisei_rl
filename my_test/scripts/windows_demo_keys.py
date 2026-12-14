"""Tap-to-switch gameplay input for the foreground Windows demo window."""
import os

class KeyboardTakeover:
    TAB, LEFT, UP, RIGHT, DOWN, SHIFT, X, C = 0x09, 0x25, 0x26, 0x27, 0x28, 0x10, 0x58, 0x43
    DIRECTIONS = {(0, 0): 0, (0, -1): 1, (0, 1): 2, (-1, 0): 3, (1, 0): 4,
                  (-1, -1): 5, (1, -1): 6, (-1, 1): 7, (1, 1): 8}

    def __init__(self, focused, down, notify=print):
        self.focused, self.down, self.notify = focused, down, notify
        self.active = self.x_was = self.c_was = False
        self.tab_was = True  # Require a release after startup or focus loss.
        self.human_frames = self.takeovers = 0

    @classmethod
    def windows(cls):
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL('user32', use_last_error=True)
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = wintypes.HWND
        u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u.GetWindowThreadProcessId.restype = wintypes.DWORD
        u.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u.GetAsyncKeyState.restype = ctypes.c_short
        my_pid = os.getpid()

        def focused():
            hwnd = u.GetForegroundWindow()
            pid = wintypes.DWORD()
            return bool(hwnd and u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                        and pid.value == my_pid)

        return cls(focused, lambda vk: bool(u.GetAsyncKeyState(vk) & 0x8000),
                   lambda s: print(s, flush=True))

    def poll(self):
        if not self.focused():
            if self.active:
                self.notify('RL control resumed (game lost focus).')
            self.active = self.x_was = self.c_was = False
            self.tab_was = True
            return None
        tab = self.down(self.TAB)
        pushed = tab and not self.tab_was
        self.tab_was = tab
        if pushed:
            self.active = not self.active
            if self.active:
                self.takeovers += 1
                self.x_was, self.c_was = self.down(self.X), self.down(self.C)
                self.notify('YOU have control. Tap Tab again to hand back to RL.')
            else:
                self.x_was = self.c_was = False
                self.notify('RL control resumed.')
        if not self.active:
            return None
        dx = int(self.down(self.RIGHT)) - int(self.down(self.LEFT))
        dy = int(self.down(self.DOWN)) - int(self.down(self.UP))
        move = self.DIRECTIONS[dx, dy] + 9 * int(self.down(self.SHIFT))
        x, c = self.down(self.X), self.down(self.C)
        skill = 1 if x and not self.x_was else 2 if c and not self.c_was else 0
        self.x_was, self.c_was = x, c
        self.human_frames += 1
        return move, skill
