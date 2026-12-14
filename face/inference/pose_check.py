"""Local prompted-expression check. No frame retention, storage or network."""
from collections import Counter
import random
import cv2

class PoseCheck:
    def __init__(self,start):
        self.prompts=["Rest your face","Gently pose a grimace","Smile"]*4
        random.SystemRandom().shuffle(self.prompts)
        self.index=0
        self.start=start
        self.responses=[]
        self.correct=self.unclear=self.false_alarms=0

    def step(self,now,answer):
        if self.index==len(self.prompts):
            return ["Pose check complete",f"Matched   {self.correct} / 12",f"Unclear   {self.unclear} / 12",
                    f"False alerts   {self.false_alarms} / 8","Personal check only","T   Back to live"]
        prompt=self.prompts[self.index]
        elapsed=now-self.start
        if 2<=elapsed<4:
            self.responses.append(answer)
        if elapsed>=4:
            pred,n=Counter(self.responses or ["unknown"]).most_common(1)[0]
            if n<5 or n<.7*len(self.responses) or pred not in ("Resting expression","Pain-like expression"):
                self.unclear+=1
            elif (pred=="Pain-like expression")==("grimace" in prompt):
                self.correct+=1
            elif pred=="Pain-like expression":
                self.false_alarms+=1
            self.responses=[]
            self.index+=1
            self.start=now
        return [f"Pose   {min(self.index+1,12)} / 12",prompt,"Keep it comfortable.",
                "Hold..." if elapsed>=2 else "Get ready","No pain required.","T   Cancel check"]

    def draw(self,canvas,now,answer):
        canvas[50:494,680:]=(30,23,17)
        for i,line in enumerate(self.step(now,answer)):
            cv2.putText(canvas,line,(690,100+i*65),cv2.FONT_HERSHEY_SIMPLEX,.62 if i==1 else .52,
                        (163,232,73) if i==1 else (237,239,233),1,cv2.LINE_AA)
