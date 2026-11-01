import copy
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
import runner as r

PROFILE = {'name':'test','look':{'stepX':150,'stepY':60},'actions':{
    'forward':{'keys':['w'],'ms':400},'interact':{'keys':['e']},'kick':{'buttons':['right']},
    'flashlight':{'keys':['f']},'inventory':{'keys':['tab']},'grab':{'buttons':['left'],'ms':2000}}}
SCENARIO = {'name':'menu to gameplay','maxSeconds':600,
    'states':{'main_menu':'Title screen with HOST button','lobby':'Lobby with Start Game button','loading':'Loading bar','gameplay':'First-person world with HUD','dead':'Death screen'},
    'steps':[
        {'id':'menu','title':'메인 메뉴','timeoutSeconds':60,'until':{'state':'main_menu'}},
        {'id':'host','title':'Host 로비','timeoutSeconds':30,'do':[{'clickText':['HOST','호스트']}],'retryEverySeconds':5,'until':{'state':'lobby'}},
        {'id':'start','title':'게임 시작','timeoutSeconds':60,'do':[{'clickText':['Start Game']}],'until':{'state':'gameplay'},'failIf':{'state':'dead'}}]}

class Frame(type(Path())):
    """Frame path that remembers which fake screen it shows."""

class FakeGame:
    """Tiny screen state machine standing in for the real Player."""
    def __init__(self,tmp,screen='main_menu',shared=None,prefix='',events=None):
        self.tmp=Path(tmp); self.screen=screen; self.t=shared if shared is not None else [0.0]; self.n=0; self.acts=[]; self.events=events if events is not None else []
        self.loading=0; self.misread=set(); self.log=''; self.prefix=prefix; self.on_act=None; self.choices=[]; self.fail_act=False
    def clock(self): return self.t[0]
    def sleep(self,s): self.t[0]+=s
    def frame(self,tag):
        self.n+=1; p=Frame(self.tmp/f'{self.prefix}{self.n:04}-{tag}.png'); Image.new('RGB',(1280,720)).save(p); p.screen=self.screen; return p
    def check(self): pass
    def emit(self,phase,**data): self.events.append((phase,{'role':self.prefix,**data}))
    def capture(self,tag):
        self.t[0]+=.3
        if self.screen=='loading':
            self.loading+=1
            if self.loading>=3: self.screen='gameplay'
        return self.frame(tag)
    def act(self,tag,keys=(),buttons=(),seconds=.08,dx=0,dy=0,at=None,moves=()):
        if self.fail_act: raise RuntimeError('Window identity changed')
        self.t[0]+=seconds+.2; self.acts.append({'keys':list(keys),'buttons':list(buttons),'seconds':seconds,'dx':dx,'dy':dy,'at':at,'moves':list(moves)})
        if at==(640,600) and self.screen=='main_menu': self.screen='lobby'
        elif at==(1100,650) and self.screen=='lobby': self.screen='loading'
        if self.on_act: self.on_act(self.acts[-1])
        return self.frame(tag)
    def classify(self,frame):
        self.t[0]+=.5
        return ('unknown' if self.n in self.misread else frame.screen),.5
    def ocr(self,frame):
        words={'main_menu':[{'text':'HOST','line':(1,1,1),'x':600,'y':590,'width':80,'height':20}],
               'lobby':[{'text':'Start','line':(1,1,2),'x':1050,'y':640,'width':40,'height':20},{'text':'Game','line':(1,1,2),'x':1100,'y':640,'width':50,'height':20},
                        {'text':'Quit','line':(1,1,3),'x':40,'y':640,'width':40,'height':20}]}
        return words.get(frame.screen,[])
    def choose(self,frame,goal,allowed,history): return self.choices.pop(0)
    positions=()
    def locate(self,frame,target): self.t[0]+=.3; return self.positions.pop(0) if self.positions else 'center'
    def delta(self,a,b): return 5.0
    def log_mark(self): return len(self.log)
    def log_since(self,mark): return self.log[mark:]
    def release(self,frame): frame.unlink()
    def keep(self,frame): pass

class Base(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.game=FakeGame(self.tmp.name)
    def run_scenario(self,scenario,profile=PROFILE):
        self.assertEqual(r.check_scenario(scenario,profile),[])
        return r.Engine(scenario,profile,self.game,self.game.clock,self.game.sleep).run()

class DocumentTests(unittest.TestCase):
    def test_sample_documents_are_valid(self):
        self.assertEqual(r.check_profile(PROFILE),[]); self.assertEqual(r.check_scenario(SCENARIO,PROFILE),[])
    def test_profile_rejects_unknown_keys_and_reserved_names(self):
        for actions in ({'jump':{'keys':['alt']}},{'look_left':{'keys':['a']}},{'x':{}},{'run':{'keys':['w'],'ms':7000}}):
            with self.subTest(actions=actions): self.assertTrue(r.check_profile({'actions':actions}))
    def test_scenario_rejects_unknown_state_action_and_target(self):
        for change in (lambda s: s['steps'][0].__setitem__('until',{'state':'basecamp'}),
                       lambda s: s['steps'][1]['do'].append({'press':'teleport'}),
                       lambda s: s['steps'][1].__setitem__('onTimeout','nowhere'),
                       lambda s: s['steps'][1]['do'].append({'explore':{'goal':'x','actions':['look_back']}}),
                       lambda s: s['steps'][1]['do'].append({'drag':{'action':'forward','ms':1000}}),
                       lambda s: s['states'].__setitem__('unknown','reserved')):
            s=copy.deepcopy(SCENARIO); change(s)
            with self.subTest(): self.assertTrue(r.check_scenario(s,PROFILE))

class TextTests(unittest.TestCase):
    def test_multi_word_and_korean_phrases_on_one_line(self):
        words=[{'text':'Start','line':(1,1,1),'x':10,'y':10,'width':40,'height':10},{'text':'Game!','line':(1,1,1),'x':60,'y':10,'width':40,'height':10},
               {'text':'게임','line':(1,1,2),'x':10,'y':40,'width':30,'height':10},{'text':'시작','line':(1,1,2),'x':50,'y':40,'width':30,'height':10}]
        self.assertEqual(r.find_text(words,['start game'])['x'],55)
        self.assertEqual(r.find_text(words,['게임 시작'])['y'],45)
        self.assertIsNone(r.find_text(words,['Game Start']))

class EngineTests(Base):
    def test_menu_to_gameplay_clicks_ocr_centers(self):
        result=self.run_scenario(SCENARIO)
        self.assertEqual(result['outcome'],'PASSED'); self.assertEqual([s['status'] for s in result['steps']],['PASSED']*3)
        self.assertEqual([a['at'] for a in self.game.acts],[(640,600),(1100,650)])
        self.assertTrue(all(a['buttons']==['left'] for a in self.game.acts))
    def test_single_misread_does_not_pass_state_step(self):
        self.game.misread={2}
        result=self.run_scenario({**SCENARIO,'steps':SCENARIO['steps'][:1]})
        self.assertEqual(result['steps'][0]['status'],'PASSED'); self.assertGreaterEqual(result['steps'][0]['polls'],3)
    def test_timeout_stops_or_continues(self):
        stuck=copy.deepcopy(SCENARIO); stuck['steps'][1]['do']=[{'clickText':['Join']}]
        result=self.run_scenario(stuck)
        self.assertEqual(result['outcome'],'FAILED'); self.assertEqual(result['steps'][-1]['status'],'TIMEOUT'); self.assertEqual(len(result['steps']),2)
        self.assertIn('ACTION_SKIPPED',[e[0] for e in self.game.events])
        self.game=FakeGame(self.tmp.name); stuck['steps'][1]['onTimeout']='continue'; stuck['steps'][2].update(timeoutSeconds=3,onTimeout='continue')
        self.assertEqual(self.run_scenario(stuck)['outcome'],'PARTIAL')
    def test_fail_condition_ends_run(self):
        self.game.screen='dead'
        result=self.run_scenario({**SCENARIO,'steps':[SCENARIO['steps'][2]]})
        self.assertEqual(result['outcome'],'FAILED'); self.assertEqual(result['steps'][0]['status'],'FAILED')
    def test_explore_stops_when_goal_state_seen_and_uses_fixed_look_step(self):
        self.game.screen='gameplay'; self.game.choices=[{'action':'look_left','reason':'wall'},{'action':'forward','reason':'door'},{'action':'forward','reason':'more'}]
        def open_door(a):
            if a['keys']==['w']: self.game.screen='inventory'
        self.game.on_act=open_door
        scenario={**SCENARIO,'states':{**SCENARIO['states'],'inventory':'Inventory panel'},
            'steps':[{'id':'walk','timeoutSeconds':60,'do':[{'explore':{'goal':'find the door','actions':['forward','look_left','look_right'],'maxActions':10}}],'until':{'state':'inventory','confirm':1}}]}
        result=self.run_scenario(scenario)
        self.assertEqual(result['outcome'],'PASSED'); self.assertEqual(self.game.choices,[{'action':'forward','reason':'more'}])
        self.assertEqual((self.game.acts[0]['dx'],self.game.acts[0]['dy']),(-150,0))
    def test_aim_turns_toward_target_then_presses_until_step_done(self):
        self.game.screen='gameplay'; self.game.positions=['far_right','left','center','center']
        def open_terminal(a):
            if a['keys']==['e'] and len([x for x in self.game.acts if x['keys']==['e']])==2: self.game.screen='inventory'  # Second press opens it.
        self.game.on_act=open_terminal
        scenario={**SCENARIO,'states':{**SCENARIO['states'],'inventory':'Terminal screen'},
            'steps':[{'id':'terminal','timeoutSeconds':60,'do':[{'aim':{'target':'terminal screen','press':'interact','approach':'forward','maxSteps':8}}],'until':{'state':'inventory','confirm':1}}]}
        result=self.run_scenario(scenario)
        self.assertEqual(result['outcome'],'PASSED')
        self.assertEqual([(a['dx'],a['keys']) for a in self.game.acts],[(225,[]),(-75,[]),(0,['e']),(0,['w']),(0,['e'])])
        self.assertEqual([d['position'] for p,d in self.game.events if p=='AIM'],['far_right','left','center','center'])
        self.assertTrue(r.check_scenario({**scenario,'steps':[{**scenario['steps'][0],'do':[{'aim':{'target':'x','press':'teleport'}}]}]},PROFILE))
    def test_aim_advance_steers_and_onlyin_blocks_wrong_place(self):
        profile={**PROFILE,'actions':{**PROFILE['actions'],'run_short':{'keys':['shift','w'],'ms':1000}}}
        self.game.screen='gameplay'; self.game.positions=['right','center','center','left','center']
        def arrive(a):
            if a['keys']==['shift','w'] and len([x for x in self.game.acts if x['keys']==['shift','w']])==3: self.game.screen='inventory'
        self.game.on_act=arrive
        states={**SCENARIO['states'],'inventory':'Truck inside'}
        scenario={**SCENARIO,'states':states,'steps':[{'id':'go','timeoutSeconds':60,'do':[{'aim':{'target':'doorway','advance':'run_short','maxSteps':10}}],'until':{'state':'inventory','confirm':1}}]}
        self.assertEqual(self.run_scenario(scenario,profile)['outcome'],'PASSED')
        self.assertEqual([(a['dx'],a['keys']) for a in self.game.acts],[(75,[]),(0,['shift','w']),(0,['shift','w']),(-75,[]),(0,['shift','w'])])
        self.game=FakeGame(self.tmp.name); self.game.screen='gameplay'; self.game.positions=['center','center','center','center']
        blocked={**scenario,'steps':[{'id':'terminal','timeoutSeconds':5,'onTimeout':'continue','do':[{'aim':{'target':'terminal','press':'interact','confirm':2,'onlyIn':['inventory'],'maxSteps':4}}],'until':{'state':'inventory','confirm':1}}]}
        self.run_scenario(blocked,profile)
        self.assertNotIn(['e'],[a['keys'] for a in self.game.acts]); self.assertIn('AIM_SKIPPED',[p for p,d in self.game.events])
    def test_profile_action_can_turn_while_holding(self):
        profile={**PROFILE,'actions':{**PROFILE['actions'],'drag_left':{'keys':['w'],'buttons':['left'],'ms':2000,'moves':[[-60,0],[-60,0]]}}}
        self.assertEqual(r.check_profile(profile),[]); self.assertTrue(r.check_profile({'actions':{'x':{'keys':['w'],'moves':[[1.5,0]]}}}))
        self.game.screen='gameplay'
        self.run_scenario({**SCENARIO,'steps':[{'id':'drag','timeoutSeconds':10,'do':[{'press':'drag_left'}],'until':{'state':'gameplay','confirm':1}}]},profile)
        self.assertEqual(self.game.acts[0]['moves'],[(-60,0),(-60,0)]); self.assertEqual(self.game.acts[0]['buttons'],['left'])
    def test_press_drag_and_log_condition(self):
        self.game.screen='gameplay'
        def write_log(a): self.game.log+='[QA] CargoDelivered id=7\n' if a['buttons']==['left'] else ''
        self.game.on_act=write_log
        scenario={**SCENARIO,'steps':[{'id':'cargo','timeoutSeconds':60,'do':[{'press':'flashlight'},{'press':'inventory'},{'press':'inventory'},
            {'drag':{'action':'grab','keys':['w'],'ms':3000,'moves':[[40,0],[40,0]]}}],'until':{'log':r'CargoDelivered id=\d+'}}]}
        result=self.run_scenario(scenario)
        self.assertEqual(result['outcome'],'PASSED')
        self.assertEqual([a['keys'] for a in self.game.acts[:3]],[['f'],['tab'],['tab']])
        self.assertEqual(self.game.acts[0]['moves'],[])
        self.assertEqual(self.game.acts[3],{'keys':['w'],'buttons':['left'],'seconds':3.0,'dx':0,'dy':0,'at':None,'moves':[(40,0),(40,0)]})

class PartyTests(unittest.TestCase):
    """Several fake players on one shared clock, driven by the round-robin scheduler."""
    HOST={**SCENARIO,'steps':[{'id':'menu','timeoutSeconds':60,'until':{'state':'main_menu'}},
        {'id':'lan','timeoutSeconds':30,'do':[{'clickAt':[0.5,0.8334]}],'until':{'state':'lobby'}},
        {'id':'crew','timeoutSeconds':120,'after':['client1:join'],'until':{'state':'lobby','confirm':1}}]}
    CLIENT={**SCENARIO,'steps':[{'id':'menu','timeoutSeconds':120,'after':['host:lan'],'until':{'state':'main_menu'}},
        {'id':'join','timeoutSeconds':30,'do':[{'clickAt':[0.5,0.8334]}],'until':{'state':'lobby'}}]}
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.t=[0.0]; self.events=[]
        self.games={role:FakeGame(self.tmp.name,shared=self.t,prefix=role,events=self.events) for role in ('host','client1')}
    def run_party(self,scenarios):
        board={}; engines={role:r.Engine(scenarios[role],PROFILE,self.games[role],self.games[role].clock,self.games[role].sleep,role=role,board=board) for role in scenarios}
        return r.schedule(engines,self.games['host'].clock,self.games['host'].sleep)
    def index(self,phase,role,step): return next(i for i,(p,d) in enumerate(self.events) if p==phase and d['role']==role and d.get('step',d.get('id'))==step)
    def test_after_waits_for_other_players_step_and_turns_interleave(self):
        results=self.run_party({'host':self.HOST,'client1':self.CLIENT})
        self.assertEqual({k:v['outcome'] for k,v in results.items()},{'host':'PASSED','client1':'PASSED'})
        self.assertLess(self.index('STEP_RESULT','host','lan'),self.index('STEP','client1','menu'))
        self.assertLess(self.index('STEP_RESULT','client1','join'),self.index('STEP','host','crew'))
        self.assertEqual([p for p,d in self.events if p=='WAITING' and d['role']=='host'],['WAITING'])
    def test_one_player_error_does_not_stop_the_others(self):
        self.games['client1'].fail_act=True
        results=self.run_party({'host':self.HOST,'client1':self.CLIENT})
        self.assertEqual(results['client1']['outcome'],'ERROR'); self.assertIn('Window identity',results['client1']['error'])
        self.assertEqual(results['host']['outcome'],'PASSED')  # A finished player never blocks 'after'.
    def test_waiting_step_times_out_when_partner_never_arrives(self):
        host={**self.HOST,'steps':[{**self.HOST['steps'][2],'after':['client1:join'],'timeoutSeconds':5}]}
        client={**self.CLIENT,'steps':[{'id':'join','timeoutSeconds':60,'until':{'state':'gameplay'}}]}
        results=self.run_party({'host':host,'client1':client})
        self.assertEqual(results['host']['steps'][0]['status'],'TIMEOUT'); self.assertEqual(results['client1']['steps'][0]['status'],'TIMEOUT')

class PartyDocumentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); d=Path(self.tmp.name)
        exe=d/'Game.exe'; exe.write_bytes(b'MZ')
        (d/'t.json').write_text(json.dumps({'name':'t','executable':str(exe),'windowedLaunch':{'registryKey':'k','valueName':'v','jsonValues':{'1':3}}}),encoding='utf-8')
        (d/'p.json').write_text(json.dumps(PROFILE),encoding='utf-8')
        (d/'h.json').write_text(json.dumps(PartyTests.HOST),encoding='utf-8'); (d/'c.json').write_text(json.dumps(PartyTests.CLIENT),encoding='utf-8')
        self.party={'name':'x','target':str(d/'t.json'),'profile':str(d/'p.json'),'players':[{'role':'host','scenario':str(d/'h.json')},{'role':'client1','scenario':str(d/'c.json')}]}
    def test_valid_party(self): self.assertEqual(r.check_party(self.party)[0],[])
    def test_in_game_bot_party_needs_game_args_not_scenarios(self):
        bot={**self.party,'driver':'inGameBot','untilPhase':'Return','players':[{'role':'host','gameArgs':['-ckg-qa-bot','host']},{'role':'client1','gameArgs':['-ckg-qa-bot','client']}]}
        self.assertEqual(r.check_party(bot)[0],[])
        self.assertTrue(r.check_party({**bot,'players':[{'role':'host'}]})[0])
        self.assertTrue(r.check_party({**bot,'untilPhase':'Swim'})[0])
        self.assertTrue(r.check_party({**bot,'driver':'robot'})[0])
    def test_watch_bots_counts_dead_bots_as_finished(self):
        run=Path(self.tmp.name)/'run'
        for role,lines in (('host',['[QA-BOT] phase Explore -> Return scene=TravelScene']),('client1',['[QA-BOT] phase Explore -> Dead scene=TravelScene'])):
            (run/role).mkdir(parents=True); (run/role/'Player.log').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        class Backend:
            def stopped(self): return False
            def windows(self,exe): return [{'pid':1},{'pid':2}]
        results={}
        r.watch_bots(run,{'maxSeconds':60,'untilPhase':'Return','extraSeconds':0},['host','client1'],Backend(),{'host':{'pid':1,'exe':'x'},'client1':{'pid':2,'exe':'x'}},results)
        self.assertEqual((results['host']['outcome'],results['client1']['outcome']),('PASSED','PARTIAL'))
        self.assertEqual(results['client1']['stoppedAt'],'사망(관전)')
    def test_profile_log_reads_loads_and_labels_stalls_by_scene_entered(self):
        log=Path(self.tmp.name)/'Player.log'
        log.write_text('\n'.join([
            '[VoiceLoading] sample transition=0 blocked=False maxFrameMs=3372.8 maxBufferMs=0.0 droppedTotal=0 pendingReset=0',
            '[QA-BOT] scene  -> MainScene',
            '[GameplayLoadMetrics] scene=Basecamp transition=Hidden->PreparingTransition elapsedInPreviousStateMs=0 progress=0 status="Preparing."',
            '[GameplayLoadMetrics] scene=Basecamp transition=PreparingTransition->CriticalStartup elapsedInPreviousStateMs=221.42 progress=0 status="Queued."',
            '[GameplayLoadMetrics] scene=Basecamp transition=CriticalStartup->Ready elapsedInPreviousStateMs=1000.5 progress=100 status="Camera wait"',
            '[VoiceLoading] sample transition=1 blocked=True maxFrameMs=286.7 maxBufferMs=0.0 droppedTotal=7 pendingReset=0',
            '[QA-BOT] scene LobbyScene -> Basecamp',
            '[VoiceLoading] sample transition=2 blocked=True maxFrameMs=2054.9 maxBufferMs=0.0 droppedTotal=7 pendingReset=0',
            '[Netcode] Failed to spawn NetworkObject for Hash 123.',
            '[Netcode] Failed to spawn NetworkObject for Hash 456.']),encoding='utf-8')
        p=r.profile_log(log)
        self.assertEqual(p['loads'],[{'scene':'Basecamp','totalMs':1222,'slowest':'Camera wait','slowestMs':1000}])
        self.assertEqual([(s['at'],s['maxFrameMs'],s['voiceDroppedTotal']) for s in p['stalls']],
                         [('MainScene',3372.8,0),('Basecamp',286.7,7),('Basecamp',2054.9,7)])
        self.assertEqual(r.warning_kinds(log),[{'tag':'Netcode','message':'Failed to spawn NetworkObject for Hash #.','count':2}])
    def test_bot_event_reads_phase_changes_and_actions_but_not_pose_lines(self):
        self.assertEqual(r.bot_event('[QA-BOT] phase Board -> Explore scene=TravelScene'),('phase Board -> Explore scene=TravelScene',('Board','Explore')))
        self.assertEqual(r.bot_event("[QA-BOT] terminal click '출발'"),("terminal click '출발'",None))
        self.assertIsNone(r.bot_event('[QA-BOT] phase=Board scene=Basecamp pos=(1.0, 0.0, 2.0) yaw=90 status=to terminal'))
        self.assertIsNone(r.bot_event('Loaded scene Basecamp'))
    def test_after_must_name_another_players_real_step(self):
        bad={**self.party,'players':[self.party['players'][0],{'role':'client2','scenario':self.party['players'][1]['scenario']}]}
        self.assertTrue(any('client1:join' in e or 'host:lan' in e for e in r.check_party(bad)[0]))
        self.assertTrue(r.check_party({**self.party,'players':self.party['players']*3})[0])  # duplicate roles, 6 players
    def test_layout_keeps_tiles_inside_work_area(self):
        size,tiles=r.layout(4,(0,30,2560,1368))  # This PC: top bar 30px, taskbar 72px.
        self.assertEqual(size,(1186,668)); self.assertEqual(tiles,[(0,30),(1186,30),(0,698),(1186,698)])
        self.assertLessEqual(tiles[-1][1]+size[1],1368); self.assertLessEqual(tiles[-1][0]+size[0],2560)
        self.assertEqual(r.layout(2,(0,0,2560,1400)),((1280,720),[(0,0),(1280,0)]))
        with self.assertRaises(RuntimeError): r.layout(4,(0,0,1024,600))
    def test_scan_log_finds_crash_and_distinct_exceptions(self):
        log=Path(self.tmp.name)/'Player.log'
        log.write_text('ok\nInvalidOperationException: YASM noise Session unavailable.\n  at X\nInvalidOperationException: YASM noise Session unavailable.\n'
            'NullReferenceException: Object reference not set\nInput System module state changed to: Shutdown.\nCrash!!!\n',encoding='utf-8')
        found=r.scan_log(log)
        self.assertEqual([(f['kind'],f['line']) for f in found],[('InvalidOperationException',2),('NullReferenceException',5),('CRASH',7)])
        self.assertEqual(r.scan_log(Path(self.tmp.name)/'missing.log'),[])
    def test_patch_settings_replaces_and_adds_ids(self):
        raw=json.dumps({'schemaVersion':1,'values':[{'id':1,'value':1.0},{'id':2,'value':1920.0},{'id':9,'value':0.5}]}).encode()+b'\0'
        out=json.loads(r.patch_settings(raw,{'1':3,'2':1280,'3':720}).rstrip(b'\0'))
        self.assertEqual({v['id']:v['value'] for v in out['values']},{1:3.0,2:1280.0,9:0.5,3:720.0}); self.assertEqual(out['schemaVersion'],1)

if __name__=='__main__':
    unittest.main()
