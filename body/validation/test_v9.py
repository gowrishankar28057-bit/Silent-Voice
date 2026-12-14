import unittest
from association_v9 import ContextEngine

class TestContext(unittest.TestCase):
    def setUp(self): self.c=ContextEngine()
    def obs(self,t,p='sitting',e=None,v=True): return self.c.update(t,p,v,e,{})
    def test_first_event(self):
        for t in range(7): self.obs(t)
        x=self.obs(7,e={'event_id':'a','region':'left_shoulder'})
        self.assertEqual(x['event_context']['posture_seconds_at_confirmation'],7)
        self.assertEqual(x['pain_status'],'undetermined')
        self.assertEqual(x['association_status'],'not_established')
    def test_repeat_and_frozen(self):
        e={'event_id':'a','region':'neck'}
        self.obs(0); a=self.obs(1,e=e); b=self.obs(2,'standing',e)
        self.assertEqual(a['event_context'],b['event_context'])
        self.obs(3,'standing'); d=self.obs(4,'standing',{'event_id':'b','region':'neck'})
        self.assertEqual(d['prior_same_region_events'],1)
        self.assertEqual(d['event_context']['posture_changes_before_confirmation'],1)
    def test_loss(self):
        self.obs(0); self.obs(1,e={'event_id':'a','region':'neck'})
        self.assertEqual(self.obs(2,v=False)['state'],'tracking_unavailable')
        self.assertEqual(self.obs(3,e={'event_id':'b','region':'neck'})['prior_same_region_events'],0)
    def test_unknown_breaks_duration(self):
        self.obs(0); self.obs(1,'unknown'); self.assertEqual(self.obs(2)['current_posture_seconds'],0)
    def test_expiry(self):
        self.obs(0,e={'event_id':'a','region':'neck'})
        for t in range(1,32): self.obs(t)
        self.assertEqual(self.obs(32,e={'event_id':'b','region':'neck'})['prior_same_region_events'],0)
    def test_gap(self):
        self.obs(0); self.assertEqual(self.obs(10)['current_posture_seconds'],0)

if __name__=='__main__': unittest.main()
