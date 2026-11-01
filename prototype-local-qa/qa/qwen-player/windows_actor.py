"""Bounded Windows Player input. No game-state or success inference.
Only bind/status are read-only; act/capture --focus require explicit operator intent.
"""
import argparse
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

KEYS = {'w':0x11,'a':0x1e,'s':0x1f,'d':0x20,'q':0x10,'e':0x12,'g':0x22,
        't':0x14,'enter':0x1c,'r':0x13,'f':0x21,'1':2,'2':3,'3':4,'4':5,'space':0x39,
        'ctrl':0x1d,'shift':0x2a,'escape':1,'tab':0x0f,'up':0x48,'down':0x50,'left':0x4b,'right':0x4d}
BUTTONS = {'left':(2,4),'right':(8,16),'middle':(32,64)}
EXTENDED = {'up','down','left','right'}
MAX_SECONDS = 6  # Long enough to drag cargo while holding the button; the watchdog deadline follows it.
MAX_MOVES = 60

class SafetyError(RuntimeError): pass

def utc(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def load_binding(path, expected_sha256=None):
    payload = Path(path).read_bytes()
    if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise SafetyError('Binding fingerprint changed')
    return json.loads(payload.decode('utf-8'))
def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
def atomic(path, data):
    temp = Path(str(path)+'.tmp-'+uuid.uuid4().hex)
    write_new(temp, data)
    os.replace(temp, path)
def exact_exe(value):
    p = Path(value)
    if not p.is_absolute(): raise SafetyError('EXE must be absolute')
    return os.path.normcase(os.path.realpath(p))
def validate_action(keys, buttons, seconds, dx, dy, at, moves=()):
    if len(set(keys)) != len(keys) or any(k not in KEYS for k in keys): raise SafetyError('Invalid/duplicate key')
    if len(set(buttons)) != len(buttons) or any(b not in BUTTONS for b in buttons): raise SafetyError('Invalid/duplicate button')
    if not math.isfinite(seconds) or not .02 <= seconds <= MAX_SECONDS: raise SafetyError(f'seconds must be .02..{MAX_SECONDS}')
    if any(type(v) is not int or abs(v)>2000 for v in (dx,dy)): raise SafetyError('delta must be integer -2000..2000')
    if at is not None and (len(at)!=2 or any(type(v) is not int for v in at)): raise SafetyError('at requires two integer client coordinates')
    if at is not None and (dx or dy): raise SafetyError('at and relative delta cannot be combined')
    if len(moves)>MAX_MOVES or any(len(m)!=2 or any(type(v) is not int or abs(v)>2000 for v in m) for m in moves): raise SafetyError(f'moves must be at most {MAX_MOVES} integer dx,dy pairs')

class KEYBDINPUT(C.Structure):
    _fields_=[('wVk',W.WORD),('wScan',W.WORD),('dwFlags',W.DWORD),('time',W.DWORD),('dwExtraInfo',C.c_size_t)]
class MOUSEINPUT(C.Structure):
    _fields_=[('dx',W.LONG),('dy',W.LONG),('mouseData',W.DWORD),('dwFlags',W.DWORD),('time',W.DWORD),('dwExtraInfo',C.c_size_t)]
class HARDWAREINPUT(C.Structure):
    _fields_=[('uMsg',W.DWORD),('wParamL',W.WORD),('wParamH',W.WORD)]
class INPUTUNION(C.Union):
    _fields_=[('ki',KEYBDINPUT),('mi',MOUSEINPUT),('hi',HARDWAREINPUT)]
class INPUT(C.Structure):
    _anonymous_=('value',)
    _fields_=[('type',W.DWORD),('value',INPUTUNION)]

class Windows:
    def __init__(self):
        if os.name!='nt': raise SafetyError('Windows only')
        self.u=C.WinDLL('user32',use_last_error=True)
        self.k=C.WinDLL('kernel32',use_last_error=True)
        signatures = [
          (self.k,'OpenProcess',[W.DWORD,W.BOOL,W.DWORD],W.HANDLE),
          (self.k,'CloseHandle',[W.HANDLE],W.BOOL),
          (self.k,'QueryFullProcessImageNameW',[W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)],W.BOOL),
          (self.k,'GetProcessTimes',[W.HANDLE,C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME)],W.BOOL),
          (self.k,'CreateMutexW',[C.c_void_p,W.BOOL,W.LPCWSTR],W.HANDLE),
          (self.k,'CreateEventW',[C.c_void_p,W.BOOL,W.BOOL,W.LPCWSTR],W.HANDLE),
          (self.k,'SetEvent',[W.HANDLE],W.BOOL),
          (self.k,'ResetEvent',[W.HANDLE],W.BOOL),
          (self.k,'WaitForSingleObject',[W.HANDLE,W.DWORD],W.DWORD),
          (self.k,'ReleaseMutex',[W.HANDLE],W.BOOL),
          (self.k,'TerminateProcess',[W.HANDLE,W.UINT],W.BOOL),
          (self.u,'GetWindowThreadProcessId',[W.HWND,C.POINTER(W.DWORD)],W.DWORD),
          (self.u,'GetForegroundWindow',[],W.HWND),
          (self.u,'IsWindow',[W.HWND],W.BOOL),
          (self.u,'IsWindowVisible',[W.HWND],W.BOOL),
          (self.u,'IsIconic',[W.HWND],W.BOOL),
          (self.u,'GetClientRect',[W.HWND,C.POINTER(W.RECT)],W.BOOL),
          (self.u,'ClientToScreen',[W.HWND,C.POINTER(W.POINT)],W.BOOL),
          (self.u,'WindowFromPoint',[W.POINT],W.HWND),
          (self.u,'GetAncestor',[W.HWND,W.UINT],W.HWND),
          (self.u,'SetForegroundWindow',[W.HWND],W.BOOL),
          (self.u,'SetCursorPos',[C.c_int,C.c_int],W.BOOL),
          (self.u,'GetCursorPos',[C.POINTER(W.POINT)],W.BOOL),
          (self.u,'GetAsyncKeyState',[C.c_int],C.c_short),
          (self.k,'GetCurrentThreadId',[],W.DWORD),
          (self.u,'AttachThreadInput',[W.DWORD,W.DWORD,W.BOOL],W.BOOL),
          (self.u,'BringWindowToTop',[W.HWND],W.BOOL),
          (self.u,'GetWindowRect',[W.HWND,C.POINTER(W.RECT)],W.BOOL),
          (self.u,'SetWindowPos',[W.HWND,W.HWND,C.c_int,C.c_int,C.c_int,C.c_int,W.UINT],W.BOOL),
          (self.u,'SendInput',[W.UINT,C.POINTER(INPUT),C.c_int],W.UINT)]
        for lib,name,args,result in signatures:
            fn=getattr(lib,name); fn.argtypes=args; fn.restype=result
        try: self.u.SetProcessDpiAwarenessContext(C.c_void_p(-4))
        except AttributeError: pass
    def identity(self,pid):
        h=self.k.OpenProcess(0x1000,False,pid)
        if not h: raise SafetyError('Process unavailable')
        try:
            buf=C.create_unicode_buffer(32768); n=W.DWORD(len(buf))
            if not self.k.QueryFullProcessImageNameW(h,0,buf,C.byref(n)): raise SafetyError('Cannot read EXE')
            ts=[W.FILETIME() for _ in range(4)]
            if not self.k.GetProcessTimes(h,*[C.byref(t) for t in ts]): raise SafetyError('Cannot read creation time')
            return {'pid':pid,'created':(ts[0].dwHighDateTime<<32)|ts[0].dwLowDateTime,'exe':exact_exe(buf.value)}
        finally: self.k.CloseHandle(h)
    def windows(self,exe):
        result=[]
        callback_type=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        def visit(hwnd,_):
            if self.u.IsWindowVisible(hwnd):
                pid=W.DWORD(); self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
                try:
                    identity=self.identity(pid.value)
                    if identity['exe']==exe:
                        identity['hwnd']=int(hwnd); result.append(identity)
                except SafetyError: pass
            return True
        callback=callback_type(visit)
        self.u.EnumWindows.argtypes=[callback_type,W.LPARAM]; self.u.EnumWindows.restype=W.BOOL
        if not self.u.EnumWindows(callback,0): raise SafetyError('Window enumeration failed')
        return result
    def check(self,binding,foreground=True):
        identity=self.identity(binding['pid'])
        if any(identity[k]!=binding[k] for k in ('pid','created','exe')): raise SafetyError('Target identity changed')
        hwnd=binding['hwnd']; pid=W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        if not self.u.IsWindow(hwnd) or pid.value!=binding['pid']: raise SafetyError('Window identity changed')
        if not self.u.IsWindowVisible(hwnd) or self.u.IsIconic(hwnd): raise SafetyError('Window hidden/minimized')
        if foreground and self.u.GetForegroundWindow()!=hwnd: raise SafetyError('Focus lost')
    def focus(self,binding):
        self.check(binding,False); hwnd=binding['hwnd']
        if self.u.GetForegroundWindow()!=hwnd: self.u.SetForegroundWindow(hwnd); time.sleep(.1)
        if self.u.GetForegroundWindow()!=hwnd:
            # A background process may not take the foreground; join the foreground thread's input queue only for the switch.
            other=self.u.GetWindowThreadProcessId(self.u.GetForegroundWindow(),None); mine=self.k.GetCurrentThreadId()
            attached=bool(other) and other!=mine and bool(self.u.AttachThreadInput(mine,other,True))
            try: self.u.BringWindowToTop(hwnd); self.u.SetForegroundWindow(hwnd)
            finally:
                if attached: self.u.AttachThreadInput(mine,other,False)
            time.sleep(.15)
        self.check(binding)
    def place(self,binding,x,y):
        """Move the window so its client area starts at desktop (x,y); size stays as the game set it."""
        self.check(binding,False); w=W.RECT(); p=W.POINT(0,0)
        if not self.u.GetWindowRect(binding['hwnd'],C.byref(w)) or not self.u.ClientToScreen(binding['hwnd'],C.byref(p)): raise SafetyError('Window rect unavailable')
        if not self.u.SetWindowPos(binding['hwnd'],None,x-(p.x-w.left),y-(p.y-w.top),0,0,0x0001|0x0004|0x0010): raise SafetyError('Window move failed')
    def unobscured(self,binding,sample=True):
        """Client rect when every sampled point hits this window, so a screen grab shows only this game.
        sample=False only reads the rect (used when nothing is captured from the window, e.g. in-game bot runs)."""
        self.check(binding,False); r=W.RECT(); p=W.POINT(0,0)
        if not self.u.GetClientRect(binding['hwnd'],C.byref(r)) or not self.u.ClientToScreen(binding['hwnd'],C.byref(p)): raise SafetyError('Client rect unavailable')
        if r.right<=0 or r.bottom<=0: raise SafetyError('Empty client')
        for fx in ((.02,.5,.98) if sample else ()):
            for fy in (.02,.5,.98):
                hit=self.u.WindowFromPoint(W.POINT(p.x+int(r.right*fx),p.y+int(r.bottom*fy))); root=self.u.GetAncestor(hit,2)
                if root!=binding['hwnd']:
                    title=C.create_unicode_buffer(120); self.u.GetWindowTextW(root,title,120)
                    raise SafetyError(f'Window obscured at {fx:.2f},{fy:.2f} by "{title.value}"')
        return (p.x,p.y,p.x+r.right,p.y+r.bottom)
    def capture_background(self,binding,output):
        from PIL import ImageGrab
        rect=self.unobscured(binding); im=ImageGrab.grab(bbox=rect,all_screens=True); self.unobscured(binding)
        with Path(output).open('xb') as stream: im.save(stream,format='PNG',compress_level=1)
        return {'screenshot_sha256':hashlib.sha256(Path(output).read_bytes()).hexdigest(),'client_rect':rect,'source_size':list(im.size),'coordinate_space':'native client pixels','background':True}
    def stopped(self): return bool(self.u.GetAsyncKeyState(0x77)&0x8000)
    def require_idle(self, keys, buttons):
        virtual={'enter':0x0d,'ctrl':0x11,'shift':0x10,'escape':0x1b,'space':0x20,'tab':0x09,'up':0x26,'down':0x28,'left':0x25,'right':0x27}
        codes=[virtual[k] if k in virtual else ord(k.upper()) for k in keys]
        codes += [{'left':1,'right':2,'middle':4}[b] for b in buttons]
        # Do not inherit physical modifiers or release a key held by the operator.
        codes += [0x10,0x11,0x12,0x5b,0x5c]
        if any(self.u.GetAsyncKeyState(v)&0x8000 for v in codes):
            raise SafetyError('Operator key/button or modifier already held')
    def rect(self,binding):
        self.check(binding); r=W.RECT(); p=W.POINT(0,0)
        if not self.u.GetClientRect(binding['hwnd'],C.byref(r)) or not self.u.ClientToScreen(binding['hwnd'],C.byref(p)): raise SafetyError('Client rect unavailable')
        if r.right<=0 or r.bottom<=0: raise SafetyError('Empty client')
        return (p.x,p.y,p.x+r.right,p.y+r.bottom)
    def point(self,binding,x,y):
        l,t,r,b=self.rect(binding)
        if not 0<=x<r-l or not 0<=y<b-t: raise SafetyError('Point outside client')
        x,y=l+x,t+y
        hit=self.u.WindowFromPoint(W.POINT(x,y))
        if self.u.GetAncestor(hit,2)!=binding['hwnd']: raise SafetyError('Point obscured')
        if not self.u.SetCursorPos(x,y): raise SafetyError('Cursor move failed')
    def check_cursor(self,binding):
        l,t,r,b=self.rect(binding); p=W.POINT()
        if not self.u.GetCursorPos(C.byref(p)): raise SafetyError('Cursor unavailable')
        if not l<=p.x<r or not t<=p.y<b: raise SafetyError('Cursor outside client')
        hit=self.u.WindowFromPoint(p)
        if self.u.GetAncestor(hit,2)!=binding['hwnd']: raise SafetyError('Cursor over another window')
    def send(self,value):
        if self.u.SendInput(1,C.byref(value),C.sizeof(INPUT))!=1: raise SafetyError('SendInput rejected')
    def key(self,name,down):
        value=INPUT(type=1); value.ki=KEYBDINPUT(0,KEYS[name],8|(0 if down else 2)|(1 if name in EXTENDED else 0),0,0); self.send(value)
    def button(self,name,down):
        value=INPUT(type=0); value.mi=MOUSEINPUT(0,0,0,BUTTONS[name][0 if down else 1],0,0); self.send(value)
    def move(self,dx,dy):
        value=INPUT(type=0); value.mi=MOUSEINPUT(dx,dy,0,1,0,0); self.send(value)
    def capture(self,binding,output):
        from PIL import ImageGrab
        rect=self.rect(binding)
        im=ImageGrab.grab(bbox=rect,all_screens=True)
        self.check(binding)
        with Path(output).open('xb') as stream: im.save(stream,format='PNG',compress_level=1)
        return {'screenshot_sha256':hashlib.sha256(Path(output).read_bytes()).hexdigest(), 'client_rect':rect, 'source_size':list(im.size), 'coordinate_space':'native client pixels'}

class PendingCleanup:
    def __init__(self,backend):
        self.backend=backend
        self.h=backend.k.CreateEventW(None,True,False,'Local\\CGW_QAPlayer_PendingCleanup')
        if not self.h: raise SafetyError('Cleanup event unavailable')
    def active(self): return self.backend.k.WaitForSingleObject(self.h,0)==0
    def set(self): self.backend.k.SetEvent(self.h)
    def clear(self): self.backend.k.ResetEvent(self.h)
    def close(self): self.backend.k.CloseHandle(self.h)

class Mutex:
    def __init__(self,backend,name):
        self.backend=backend; self.h=backend.k.CreateMutexW(None,False,name); self.owned=False
        if not self.h: raise SafetyError('Mutex unavailable')
    def acquire(self,ms=0):
        result=self.backend.k.WaitForSingleObject(self.h,ms)
        self.owned=result in (0,0x80)
        return self.owned
    def close(self):
        if self.owned: self.backend.k.ReleaseMutex(self.h)
        self.backend.k.CloseHandle(self.h)

def release(backend,keys,buttons):
    errors=[]
    for kind,names in ((backend.key,keys),(backend.button,buttons)):
        for name in reversed(names):
            try: kind(name,False)
            except Exception as exc: errors.append(str(exc))
    return errors

def perform(backend,binding,keys,buttons,seconds,dx,dy,at,stop_path,clock=time.monotonic,sleep=time.sleep,moves=()):
    validate_action(keys,buttons,seconds,dx,dy,at,moves)
    owned_keys=[]; owned_buttons=[]; started=clock(); started_utc=utc(); error=None
    def guard():
        backend.check(binding)
        if Path(stop_path).exists() or GLOBAL_STOP.exists(): raise SafetyError('Persistent stop active')
        if backend.stopped():
            Path(stop_path).touch(); raise SafetyError('F8 stop')
    try:
        guard()
        if at is not None: backend.point(binding,*at)
        if dx or dy: guard(); backend.move(dx,dy)
        for key in keys:
            guard(); owned_keys.append(key); backend.key(key,True)
        for button in buttons:
            guard(); backend.check_cursor(binding); owned_buttons.append(button); backend.button(button,True)
        held=clock(); deadline=held+seconds; pending=list(moves)
        while clock()<deadline:
            guard()
            # Relative mouse moves are spread evenly over the hold, e.g. turning while dragging cargo.
            if pending and clock()>=held+seconds*(len(moves)-len(pending)+1)/(len(moves)+1): backend.move(*pending.pop(0))
            sleep(min(.01,max(0,deadline-clock())))
        guard()
    except BaseException as exc: error=str(exc)
    finally: errors=release(backend,owned_keys,owned_buttons)
    return {'started_utc':started_utc,'elapsed_seconds':clock()-started,'error':error,'release_errors':errors,'owned_keys':owned_keys,'owned_buttons':owned_buttons}

GLOBAL_STOP = Path(__file__).resolve().parent / '.input-stop'

def fail_closed(state):
    # A failed cleanup blocks other bindings as well, until explicit reset-stop.
    Path(state['stop_path']).touch()
    GLOBAL_STOP.touch()

def watchdog(state_path):
    state=read(state_path); backend=Windows()
    actor=None; mutex=None; pending=None
    result={'utc':utc(),'actor_pid':state['actor_pid'],'release_errors':[],'error':None,'exit_code':0}
    try:
        # Hold a handle to this actor before readiness. No PID reuse, no game kill.
        actor=backend.k.OpenProcess(0x100001,False,state['actor_pid'])
        if not actor: raise SafetyError('Watchdog cannot pin actor')
        mutex=Mutex(backend,state['mutex'])
        pending=PendingCleanup(backend); pending.set()
        Path(str(state_path)+'.ready').touch()
        timeout=max(0,int((state['deadline']-time.monotonic())*1000))
        if not mutex.acquire(timeout):
            fail_closed(state)
            result['timed_out']=True
            if not backend.k.TerminateProcess(actor,91): raise SafetyError('Actor termination failed')
            if not mutex.acquire(5000): raise SafetyError('Cleanup ownership unavailable after timeout')
        state=read(state_path)
        if state.get('armed') and not state.get('released'):
            result['release_errors']=release(backend,state['keys'],state['buttons'])
            if result['release_errors']: raise SafetyError('Watchdog release failed')
        if result.get('timed_out'): raise SafetyError('Actor exceeded watchdog timeout')
    except BaseException as exc:
        result['error']=str(exc); result['exit_code']=2
        fail_closed(state)
    finally:
        # Publish cleanup disposition before admitting a later actor.
        try: atomic(str(state_path)+'.watchdog.json',result)
        except BaseException:
            fail_closed(state); result['exit_code']=3
        if mutex: mutex.close()
        if pending: pending.clear(); pending.close()
        if actor: backend.k.CloseHandle(actor)
    return result['exit_code']

def main(argv=None, emit=True):
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    for name in ('status','bind'):
        p=sub.add_parser(name); p.add_argument('--exe',required=True)
        if name=='bind': p.add_argument('--pid',type=int,required=True); p.add_argument('--output',required=True)
    for name in ('capture','act','stop','reset-stop'):
        p=sub.add_parser(name); p.add_argument('--binding',required=True)
        if name in ('capture','act'):
            p.add_argument('--output',required=True); p.add_argument('--focus',action='store_true')
            p.add_argument('--expected-binding-sha256')
            if name=='capture': p.add_argument('--background',action='store_true',help='Unobscured window only; no focus change and no input ownership')
        if name=='act':
            p.add_argument('--keys',nargs='*',default=[]); p.add_argument('--buttons',nargs='*',default=[])
            p.add_argument('--seconds',type=float,default=.2); p.add_argument('--dx',type=int,default=0); p.add_argument('--dy',type=int,default=0); p.add_argument('--at',nargs=2,type=int,help='Native client pixel coordinates matching the captured image; cannot combine with dx/dy')
            p.add_argument('--moves',nargs='*',default=[],type=lambda v: tuple(int(x) for x in v.split(',')),help='dx,dy pairs spread over the hold')
    p=sub.add_parser('_watchdog'); p.add_argument('--state',required=True)
    args=parser.parse_args(argv)
    if not emit and args.command not in ('capture','act'):
        raise SafetyError('Embedded actor supports capture/act only')
    if args.command=='_watchdog': return watchdog(args.state)
    backend=Windows()
    if args.command in ('status','bind'):
        matches=backend.windows(exact_exe(args.exe))
        if args.command=='status': print(json.dumps(matches,indent=2)); return 0
        matches=[m for m in matches if m['pid']==args.pid]
        if len(matches)!=1: raise SafetyError('Bind requires exactly one visible window for this PID')
        write_new(args.output,matches[0]); print(json.dumps(matches[0])); return 0
    binding=load_binding(args.binding,getattr(args,'expected_binding_sha256',None))
    binding_path=Path(args.binding).resolve(); stop_path=Path(str(binding_path)+'.stop')
    if args.command=='stop': stop_path.touch(); print('Persistent stop set'); return 0
    backend.check(binding,False)
    if args.command=='reset-stop':
        if backend.stopped(): raise SafetyError('F8 is still pressed')
        reset_mutex=Mutex(backend,'Local\\CGW_QAPlayer_InputOwner')
        reset_pending=PendingCleanup(backend)
        try:
            if not reset_mutex.acquire() or reset_pending.active(): raise SafetyError('Cannot reset during action or cleanup')
            stop_path.unlink(missing_ok=True); GLOBAL_STOP.unlink(missing_ok=True)
        finally: reset_mutex.close(); reset_pending.close()
        print('Persistent stop cleared'); return 0
    from PIL import ImageGrab  # Dependency preflight before any input or focus.
    output=Path(args.output).resolve()
    if output.exists() or Path(str(output)+'.jsonl').exists(): raise SafetyError('Evidence path already exists')
    if args.command=='capture' and args.background:
        # Read-only grab of a tiled, unobscured window: no focus change, so no input mutex or watchdog is needed.
        event={'utc':utc(),'target':binding,'command':'capture','background':True}
        try:
            if args.focus: raise SafetyError('--background cannot be combined with --focus')
            event.update(backend.capture_background(binding,output))
        except BaseException as exc: event['error']=str(exc)
        with Path(str(output)+'.jsonl').open('x',encoding='utf-8') as stream: stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        if emit: print(json.dumps(event,ensure_ascii=False)); return 1 if event.get('error') else 0
        return event
    if stop_path.exists() or GLOBAL_STOP.exists(): raise SafetyError('Persistent stop active')
    if args.command=='act': validate_action(args.keys,args.buttons,args.seconds,args.dx,args.dy,args.at,args.moves)
    hold=args.seconds if args.command=='act' else 0
    # Global per-user input ownership, including guard cleanup; not per binding.
    name='Local\\CGW_QAPlayer_InputOwner'
    mutex=Mutex(backend,name)
    if not mutex.acquire(): mutex.close(); raise SafetyError('Another actor/watchdog owns input')
    pending=PendingCleanup(backend)
    if pending.active() or stop_path.exists() or GLOBAL_STOP.exists():
        mutex.close(); pending.close(); raise SafetyError('Previous cleanup pending or persistent stop active')
    event={'utc':utc(),'monotonic':time.monotonic(),'target':binding,'command':args.command,'requested':vars(args),'gameplay_verdict':'NOT_EVALUATED'}
    state_path=None; state=None; child=None
    try:
        if args.focus: backend.focus(binding)
        backend.check(binding)
        # Bound capture as well as input: a hung grab must not retain ownership.
        state_path=Path(str(output)+'.watchdog-state.json')
        state={'actor_pid':os.getpid(),'mutex':name,'deadline':time.monotonic()+5+hold,'keys':getattr(args,'keys',[]),'buttons':getattr(args,'buttons',[]),'released':False,'armed':False,'stop_path':str(stop_path)}
        write_new(state_path,state)
        child=subprocess.Popen([sys.executable,__file__,'_watchdog','--state',str(state_path)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,creationflags=0x08000000)
        ready=Path(str(state_path)+'.ready'); limit=time.monotonic()+2
        while not ready.exists():
            if child.poll() is not None or time.monotonic()>limit: raise SafetyError('Watchdog not ready')
            time.sleep(.01)
        backend.check(binding)
        if args.command=='act':
            backend.require_idle(args.keys,args.buttons)
            state['armed']=True; atomic(state_path,state)
            event.update(perform(backend,binding,args.keys,args.buttons,args.seconds,args.dx,args.dy,args.at,stop_path,moves=args.moves))
            if not event['release_errors']:
                state['released']=True; atomic(state_path,state)
            if event['error'] or event['release_errors']: raise SafetyError(event['error'] or 'Release failed')
        event.update(backend.capture(binding,output))
    except BaseException as exc:
        event['error']=str(exc)
    finally:
        mutex.close(); pending.close()
        if child:
            try:
                event['watchdog_exit_code']=child.wait(timeout=6+hold)
                receipt=Path(str(state_path)+'.watchdog.json')
                if receipt.exists(): event['watchdog']=read(receipt)
                if event['watchdog_exit_code'] or not receipt.exists():
                    fail_closed(state); event['error']=event.get('error') or 'Watchdog failed or receipt missing'
            except subprocess.TimeoutExpired:
                fail_closed(state); event['error']='Watchdog pending; persistent stop set'
        event['completed_utc']=utc(); event['completed_monotonic']=time.monotonic()
        with Path(str(output)+'.jsonl').open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
    if emit:
        print(json.dumps(event,ensure_ascii=False))
        return 1 if event.get('error') else 0
    return event

if __name__=='__main__':
    try: sys.exit(main())
    except Exception as exc:
        print(json.dumps({'error':str(exc),'utc':utc()}),file=sys.stderr); sys.exit(1)
