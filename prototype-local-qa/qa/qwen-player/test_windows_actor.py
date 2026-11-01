import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import windows_actor as q

class Backend:
    def __init__(self): self.events=[]; self.calls=0; self.fail_at=None; self.f8=False; self.key_error=False
    def check(self,binding,foreground=True):
        self.calls+=1
        if self.calls==self.fail_at: raise q.SafetyError('Focus/identity lost')
    def check_cursor(self,binding): pass
    def stopped(self): return self.f8
    def key(self,name,down):
        self.events.append(('key',name,down))
        if down and self.key_error: raise q.SafetyError('injection error')
    def button(self,name,down): self.events.append(('button',name,down))
    def move(self,x,y): self.events.append(('move',x,y))
    def point(self,binding,x,y): self.events.append(('point',x,y))

class Clock:
    def __init__(self): self.now=0
    def clock(self): return self.now
    def sleep(self,value): self.now+=value

class TestActions(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.global_patch=patch.object(q,'GLOBAL_STOP',Path(self.tmp.name)/'global-stop'); self.global_patch.start(); self.addCleanup(self.global_patch.stop)
        self.stop=Path(self.tmp.name)/'stop'; self.b=Backend(); self.c=Clock()
    def run_action(self,keys=None,buttons=None):
        return q.perform(self.b,{},keys or ['w'],buttons or [],.02,0,0,None,self.stop,self.c.clock,self.c.sleep)
    def test_normal_release(self):
        result=self.run_action(buttons=['left'])
        self.assertIsNone(result['error']); self.assertEqual(result['release_errors'],[])
        self.assertIn(('key','w',False),self.b.events); self.assertIn(('button','left',False),self.b.events)
    def test_identity_mismatch_before_input(self):
        self.b.fail_at=1; result=self.run_action()
        self.assertIn('lost',result['error']); self.assertEqual(self.b.events,[])
    def test_focus_loss_releases(self):
        self.b.fail_at=3; result=self.run_action()
        self.assertIn('lost',result['error']); self.assertEqual(self.b.events,[('key','w',True),('key','w',False)])
    def test_cursor_outside_target_prevents_click_and_releases_key(self):
        def reject(binding): raise q.SafetyError('Cursor outside client')
        self.b.check_cursor=reject
        result=self.run_action(buttons=['left'])
        self.assertIn('Cursor outside',result['error'])
        self.assertEqual(self.b.events,[('key','w',True),('key','w',False)])
    def test_injection_error_releases(self):
        self.b.key_error=True; result=self.run_action()
        self.assertIn('injection error',result['error']); self.assertEqual(self.b.events[-1],('key','w',False))
    def test_persistent_stop(self):
        self.stop.touch(); self.assertIn('stop',self.run_action()['error']); self.assertEqual(self.b.events,[])
    def test_global_stop_blocks_different_binding(self):
        q.GLOBAL_STOP.touch()
        self.assertIn('Persistent stop',self.run_action()['error']); self.assertEqual(self.b.events,[])
    def test_f8_persists(self):
        self.b.f8=True; self.assertIn('F8',self.run_action()['error']); self.assertTrue(self.stop.exists())
    def test_bad_duration(self):
        for value in (0,.019,q.MAX_SECONDS+.001,float('nan'),float('inf')):
            with self.subTest(value=value),self.assertRaises(q.SafetyError): q.validate_action([],[],value,0,0,None)
    def test_forbidden_keys(self):
        for keys in (['alt'],['win'],['text'],['w','w'],['W'],['ctrl+q']):
            with self.subTest(keys=keys),self.assertRaises(q.SafetyError): q.validate_action(keys,[],.2,0,0,None)
    def test_bad_button_and_delta(self):
        for args in (([],['left','left'],.2,0,0,None),([],[],.2,2001,0,None),([],[],.2,1.2,0,None),([],[],.2,0,0,[1]),([],[],.2,1,0,[10,10])):
            with self.assertRaises(q.SafetyError): q.validate_action(*args)
    def test_drag_moves_spread_over_hold_then_release(self):
        result=q.perform(self.b,{},['w'],['left'],.3,0,0,None,self.stop,self.c.clock,self.c.sleep,moves=[(40,0),(40,0)])
        self.assertIsNone(result['error']); self.assertEqual(result['owned_buttons'],['left'])
        self.assertEqual([e for e in self.b.events if isinstance(e,tuple) and e[0]=='move'],[('move',40,0),('move',40,0)])
    def test_bad_moves_and_tab_key(self):
        q.validate_action(['tab'],[],.2,0,0,None)
        for moves in ([(1,)],[(1.5,0)],[(2001,0)],[(1,1)]*(q.MAX_MOVES+1)):
            with self.subTest(moves=moves),self.assertRaises(q.SafetyError): q.validate_action([],['left'],.2,0,0,None,moves)
    def test_release_continues_after_error(self):
        def fail(name,down):
            self.b.events.append(name)
            if name=='a': raise RuntimeError('failed a')
        self.b.key=fail
        self.assertEqual(q.release(self.b,['w','a'],[]),['failed a']); self.assertEqual(self.b.events,['a','w'])
    def test_client_coordinates_map_to_desktop(self):
        class U:
            def WindowFromPoint(self,p): self.point=(p.x,p.y); return 12
            def GetAncestor(self,*a): return 12
            def SetCursorPos(self,x,y): self.cursor=(x,y); return True
        b=object.__new__(q.Windows); b.u=U(); b.rect=lambda binding:(100,200,900,800)
        b.point({'hwnd':12},50,60)
        self.assertEqual(b.u.point,(150,260)); self.assertEqual(b.u.cursor,(150,260))
        with self.assertRaises(q.SafetyError): b.point({'hwnd':12},800,20)
    def test_create_once(self):
        q.write_new(self.stop,{'x':1})
        with self.assertRaises(FileExistsError): q.write_new(self.stop,{})
    def test_mutex_exclusive_and_abandoned(self):
        class K:
            def CreateMutexW(self,*args): return 17
            def WaitForSingleObject(self,*args): return self.result
            def ReleaseMutex(self,*args): self.released=True
            def CloseHandle(self,*args): pass
        k=K(); b=type('B',(),{'k':k})(); k.result=258; k.released=False
        m=q.Mutex(b,'fake'); self.assertFalse(m.acquire()); m.close(); self.assertFalse(k.released)
        k.result=0x80; m=q.Mutex(b,'fake'); self.assertTrue(m.acquire()); m.close(); self.assertTrue(k.released)
    def test_watchdog_waits_for_ownership_before_release(self):
        events=[]
        class K:
            def OpenProcess(self,*a): return 42
            def TerminateProcess(self,*a): events.append(('terminate',a[0])); return True
            def CloseHandle(self,*a): pass
        backend=Backend(); backend.k=K()
        backend.key=lambda name,down: events.append(('key',name,down))
        class M:
            def __init__(self,*a): self.calls=0
            def acquire(self,ms):
                self.calls+=1; events.append(('acquire',self.calls))
                return self.calls>1
            def close(self): events.append(('close',))
        class P:
            def __init__(self,*a): pass
            def set(self): pass
            def clear(self): pass
            def close(self): pass
        state={'stop_path':str(self.stop),'actor_pid':123,'mutex':'test','deadline':0,'keys':['w'],'buttons':[],'armed':True,'released':False}
        path=Path(self.tmp.name)/'watchdog.json'; q.write_new(path,state)
        with patch.object(q,'Windows',return_value=backend),patch.object(q,'Mutex',M),patch.object(q,'PendingCleanup',P):
            self.assertEqual(q.watchdog(path),2)
        self.assertTrue(self.stop.exists()); self.assertTrue(q.GLOBAL_STOP.exists())
        self.assertEqual(events[:4],[('acquire',1),('terminate',42),('acquire',2),('key','w',False)])
    def test_unarmed_watchdog_never_releases(self):
        class K:
            def OpenProcess(self,*a): return 42
            def CloseHandle(self,*a): pass
        backend=Backend(); backend.k=K()
        class M:
            def __init__(self,*a): pass
            def acquire(self,*a): return True
            def close(self): pass
        class P:
            def __init__(self,*a): pass
            def set(self): pass
            def clear(self): pass
            def close(self): pass
        path=Path(self.tmp.name)/'watchdog.json'
        q.write_new(path,{'stop_path':str(self.stop),'actor_pid':123,'mutex':'test','deadline':0,'keys':['w'],'buttons':[],'armed':False,'released':False})
        with patch.object(q,'Windows',return_value=backend),patch.object(q,'Mutex',M),patch.object(q,'PendingCleanup',P):
            self.assertEqual(q.watchdog(path),0)
        self.assertEqual(backend.events,[])
    def test_watchdog_release_failure_stops_all_bindings(self):
        from unittest.mock import MagicMock
        backend=Backend(); backend.k=MagicMock(); backend.k.OpenProcess.return_value=42
        def fail(name,down): raise q.SafetyError('release rejected')
        backend.key=fail
        mutex=MagicMock(); mutex.acquire.return_value=True
        path=Path(self.tmp.name)/'watchdog.json'
        q.write_new(path,{'stop_path':str(self.stop),'actor_pid':123,'mutex':'test','deadline':0,'keys':['w'],'buttons':[],'armed':True,'released':False})
        with patch.object(q,'Windows',return_value=backend),patch.object(q,'Mutex',return_value=mutex),patch.object(q,'PendingCleanup'):
            self.assertEqual(q.watchdog(path),2)
        self.assertTrue(self.stop.exists()); self.assertTrue(q.GLOBAL_STOP.exists())
        self.assertEqual(q.read(str(path)+'.watchdog.json')['release_errors'],['release rejected'])
    def test_watchdog_cannot_terminate_actor_stops_without_unowned_release(self):
        from unittest.mock import MagicMock
        backend=Backend(); backend.k=MagicMock(); backend.k.OpenProcess.return_value=42; backend.k.TerminateProcess.return_value=False
        mutex=MagicMock(); mutex.acquire.return_value=False
        path=Path(self.tmp.name)/'watchdog.json'
        q.write_new(path,{'stop_path':str(self.stop),'actor_pid':123,'mutex':'test','deadline':0,'keys':['w'],'buttons':[],'armed':True,'released':False})
        with patch.object(q,'Windows',return_value=backend),patch.object(q,'Mutex',return_value=mutex),patch.object(q,'PendingCleanup'):
            self.assertEqual(q.watchdog(path),2)
        self.assertTrue(q.GLOBAL_STOP.exists()); self.assertEqual(backend.events,[])
        self.assertIn('termination failed',q.read(str(path)+'.watchdog.json')['error'])
    def test_windows_x64_input_layout(self):
        if q.os.name!='nt': self.skipTest('Windows ABI check')
        self.assertEqual(q.C.sizeof(q.INPUT),40); self.assertEqual(q.INPUT.value.offset,8)

if __name__=='__main__': unittest.main()
