"""Kinematic upright feasibility inside frozen action/soft-joint bounds.

Diagnostic only: fixed root pose and inverse kinematics do not establish
contact dynamics, actuator feasibility, startup, robustness or policy acceptance.
"""


def main():
    import sys,json
    from pathlib import Path
    import numpy as np,mujoco
    from scipy.optimize import least_squares
    w=Path(__file__).resolve().parents[1];sys.path.insert(0,str(w/'code'));import bootstrap
    from sunday_locomotion.env_cfg import robot_spec
    from week7_locomotion.mdp import arm_pose_bank
    from week7_locomotion.curriculum import ARM_NAMES
    h=json.loads((w.parent/'Week4/policies/joystick_walking_r25_300/dynamics/arm_home.json').read_text());m=robot_spec(w.parent/'Week4/policies/joystick_walking_r25_300/dynamics/sunday_a1_locomotion.xml').compile();d=mujoco.MjData(m)
    legs=h['leg_order'];jids=np.array([m.joint(n).id for n in legs]);qa=m.jnt_qposadr[jids];q0=np.array([h['joint_pos'][n] for n in legs]);scales=np.array([.65 if 'knee' in n else .45 if 'roll' in n else .35 for n in legs]);limits=m.jnt_range[jids];center=limits.mean(1);half=(limits[:,1]-limits[:,0])*.45;lo=np.maximum(q0-scales,center-half);hi=np.minimum(q0+scales,center+half)
    root=m.body('base_link').id;sites=[m.site(n+'_sole').id for n in ('l','r')];bank=arm_pose_bank().numpy();names=('home','lift','spread','lift_spread','full_lift','full_spread','asymmetric');answers=[]
    def init(pose):
     mujoco.mj_resetData(m,d);d.qpos[:3]=[0,0,h['root_height']];d.qpos[3:7]=[1,0,0,0]
     for n,v in h['joint_pos'].items():
      j=m.joint(n).id;d.qpos[m.jnt_qposadr[j]]=v
     for n,off in zip(ARM_NAMES,bank[pose]):
      j=m.joint(n).id;low,high=m.jnt_range[j];c=(low+high)/2;r=(high-low)*.45;d.qpos[m.jnt_qposadr[j]]=np.clip(h['joint_pos'][n]+off,c-r,c+r)
    def values(q):
     d.qpos[qa]=q;mujoco.mj_forward(m,d);r=d.site_xmat[sites].reshape(2,3,3);pos=d.site_xpos[sites].copy();yaw=np.arctan2(-r[:,1,1],-r[:,0,1]);com=d.subtree_com[root,:2].copy();return pos,r,yaw,com
    def residual(q):
     pos,r,yaw,com=values(q)
     return np.r_[pos[:,2]/.002,r[:,2,:2].ravel()/.03,yaw/.05,(com-pos[:,:2].mean(0))/.005,((pos[0,1]-pos[1,1])-.14)/.005,(pos[0,0]-pos[1,0])/.005,.02*(q-q0)/scales]
    for pose,name in enumerate(names):
     init(pose);nom=values(q0);sol=least_squares(residual,q0,bounds=(lo+1e-9,hi-1e-9),max_nfev=600,ftol=1e-11,xtol=1e-11,gtol=1e-11);pos,r,yaw,com=values(sol.x);raw=(sol.x-q0)/scales
     result=dict(pose=name,success=bool(sol.success),cost=float(sol.cost),foot_z_m=pos[:,2].tolist(),foot_tilt_deg=(np.arccos(np.clip(r[:,2,2],-1,1))*180/np.pi).tolist(),foot_yaw_deg=(yaw*180/np.pi).tolist(),com_offset_from_foot_midpoint_m=(com-pos[:,:2].mean(0)).tolist(),width_m=float(pos[0,1]-pos[1,1]),maximum_raw_action=float(abs(raw).max()),raw_actions=dict(zip(legs,raw.tolist())),joint_positions=dict(zip(legs,sol.x.tolist())),nominal_com_offset_m=(nom[3]-nom[0][:,:2].mean(0)).tolist())
     answers.append(result);print(name,'cost',round(sol.cost,6),'z',np.round(pos[:,2],5),'tilt',np.round(result['foot_tilt_deg'],3),'yaw',np.round(result['foot_yaw_deg'],3),'COM',np.round(result['com_offset_from_foot_midpoint_m'],5),'maxraw',round(result['maximum_raw_action'],4),flush=True)
    (w/'results/R27_Upright_Kinematic_Feasibility_20261213.json').write_text(json.dumps(dict(diagnostic_only=True,root_pitch_deg=0.,root_height_m=h['root_height'],action_ranges_changed=False,soft_joint_limit_factor=.9,cases=answers,note='Kinematic feasibility only. No actuator/contact dynamics, startup or noise acceptance is asserted.'),indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=="__main__":main()
