"""Training-only Home tangent that retains foot lateral placement/roll/yaw.

Joint labels are CAD labels, not body axes. Use the frozen model Jacobians in
the root frame and actual action scales; allow the complementary joint-space
directions to adapt torso pitch. This is a local linear prior, not a hard
kinematic constraint or an additional policy input.
"""
import numpy as np
import torch


def projector(rows):
    rows=torch.as_tensor(rows,dtype=torch.float64)
    if rows.ndim!=2 or rows.shape[1]!=12 or not bool(torch.isfinite(rows).all()):raise ValueError('Expected finite foot Jacobian rows with12 leg columns')
    normalized=rows/rows.norm(dim=1,keepdim=True).clamp(min=1e-12)
    _,singular,vh=torch.linalg.svd(normalized,full_matrices=False)
    basis=vh[singular>1e-6]
    if len(basis)!=6:raise ValueError('Expected six independent foot lateral/roll/yaw constraints')
    result=basis.T@basis
    return result.to(dtype=torch.float32)


def build(env):
    import mujoco
    model=env.sim.mj_model;data=mujoco.MjData(model);robot=env.scene['robot']
    for index,name in enumerate(robot.joint_names):
        joint=model.joint('robot/'+name).id
        data.qpos[int(model.jnt_qposadr[joint])]=float(robot.data.default_joint_pos[0,index])
    mujoco.mj_forward(model,data)
    action=env.action_manager.get_term('residual');legs=action.leg_columns.tolist()
    names=[action.names[i] for i in legs]
    dofs=[int(model.jnt_dofadr[model.joint('robot/'+name).id]) for name in names]
    scales=action.scales[legs].detach().cpu().numpy()
    rotation=data.xmat[model.body('robot/base_link').id].reshape(3,3)
    rows=[]
    for site in ('l_sole','r_sole'):
        position=np.zeros((3,model.nv));angular=np.zeros_like(position)
        mujoco.mj_jacSite(model,data,position,angular,model.site('robot/'+site).id)
        position=(rotation.T@position[:,dofs])*scales[None,:]
        angular=(rotation.T@angular[:,dofs])*scales[None,:]
        rows.extend([angular[0],angular[2],position[1]/.1])
    rows=np.asarray(rows);matrix=projector(rows)
    metadata=dict(schema='r27.foot_tangent_prior.v15',anchor='Frozen nominal Home in the root body frame',
        leg_names=names,action_scales=scales.tolist(),row_order=['left_roll','left_yaw','left_lateral_per_0.1m','right_roll','right_yaw','right_lateral_per_0.1m'],
        jacobian_rows=rows.tolist(),projection=matrix.tolist(),rank=6,
        scope='Training-only local linear foot prior; no action/model/observation or acceptance changes')
    return matrix.to(env.device),metadata
