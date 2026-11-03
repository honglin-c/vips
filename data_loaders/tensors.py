import torch
import numpy as np

import torch

def lengths_to_mask(lengths, max_len):
    """
    Returns (B, max_len) mask where each row has True for valid time steps.
    """
    # Broadcast compare: [B, max_len] < [B, 1]
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask


def n_joints_to_mask(n_joints, max_joints):
    """
    Returns (B, J+1, J+1) mask where each [i, j] is 1 if both joints are valid.
    """
    # Create (B, J+1) joint mask
    joint_mask = torch.arange(max_joints + 1, device=n_joints.device).expand(len(n_joints), max_joints + 1) < (n_joints.unsqueeze(1) + 1)
    # Outer product: valid joint pairs
    mask = joint_mask.unsqueeze(2).float() * joint_mask.unsqueeze(1).float()
    return mask


def length_to_temp_mask(max_len_mask, lengths, max_len):
    """
    Returns (B, T+1, T+1) temporal mask for valid frame pairs ANDed with input mask.
    """
    # Create (B, T+1) time mask
    time_mask = torch.arange(max_len + 1, device=lengths.device).expand(len(lengths), max_len + 1) < (lengths.unsqueeze(1) + 1)
    # Outer product: valid frame pairs
    pairwise_mask = time_mask.unsqueeze(2).float() * time_mask.unsqueeze(1).float()
    # Combine with external mask
    mask = pairwise_mask.logical_and(max_len_mask)
    return mask

def collate_tensors(batch):
    """
    Pads variable-size tensors in a batch to the same shape, returning a single stacked tensor.
    """
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    size = (len(batch),) + tuple(max_size)
    canvas = batch[0].new_zeros(size=size)
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas

def create_padded_relation(relation_np, max_joints, n_joints):
    # it counts on spatial attention masks!
    relation = torch.from_numpy(relation_np)
    padded_relation = torch.zeros((max_joints, max_joints)) 
    padded_relation[:n_joints, :n_joints ] = relation
    return padded_relation

def truebones_collate(batch):
    notnone_batches = [b for b in batch if b is not None]
    databatch = [b['inp'] for b in notnone_batches]
    tposfirstframebatch = [b['tpos_first_frame'] for b in notnone_batches]
    meanbatch = [b['mean'] for b in notnone_batches]
    stdbatch = [b['std'] for b in notnone_batches]
    if 'lengths' in notnone_batches[0]:
        lenbatch = [b['lengths'] for b in notnone_batches]
    else:
        lenbatch = [len(b['inp'][0][0]) for b in notnone_batches]
    if 'n_joints' in notnone_batches[0]:
        jointsnumbatch = [b['n_joints'] for b in notnone_batches]
    else:
        jointsnumbatch = [22 for b in notnone_batches] #smpl n_joints 
        
    if 'temporal_mask' in notnone_batches[0]:
        temporalmasksbatch = [b['temporal_mask'] for b in notnone_batches]
    if 'crop_start_ind' in notnone_batches[0]:
        cropstartindbatch = [b['crop_start_ind'] for b in notnone_batches]
        cropstartindTensor = torch.as_tensor(cropstartindbatch)
    
    databatchTensor = collate_tensors(databatch)
    tposfirstframebatchTensor = collate_tensors(tposfirstframebatch)
    meanbatchTensor = collate_tensors(meanbatch)
    stdbatchTensor = collate_tensors(stdbatch)
    lenbatchTensor = torch.as_tensor(lenbatch)
    lengthsmaskbatchTensor = lengths_to_mask(lenbatchTensor, databatchTensor.shape[-1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting
    jointsnumbatchTensor = torch.as_tensor(jointsnumbatch)
    jointsmaskbatchTensor = n_joints_to_mask(jointsnumbatchTensor, databatchTensor.shape[1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting

    collated_temporalmasksbatch = collate_tensors(temporalmasksbatch)
    maskbatchTensor = length_to_temp_mask(collated_temporalmasksbatch, lenbatchTensor, collated_temporalmasksbatch[0].size(0) - 1).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting

    motion = databatchTensor
    cond = {'y': {'mask': maskbatchTensor, 'lengths': lenbatchTensor, 'lengths_mask': lengthsmaskbatchTensor, 'tpos_first_frame': tposfirstframebatchTensor, 'crop_start_ind': cropstartindTensor, 'mean': meanbatchTensor, 'std':stdbatchTensor}}
    
    if 'object_type' in notnone_batches[0]:
        objecttypebatch = [b['object_type'] for b in notnone_batches]
        cond['y'].update({'object_type': objecttypebatch})
    
    if 'parents' in notnone_batches[0]:
        parentsbatch = [b['parents'] for b in notnone_batches]
        parentsbatch = [torch.from_numpy(p) if isinstance(p, np.ndarray) else p for p in parentsbatch]
        parentsbatchTensor = collate_tensors(parentsbatch)
        cond['y'].update({'parents': parentsbatchTensor})

    if 'joints_names_embs' in notnone_batches[0]:
        jointsnamesembsbatch = [b['joints_names_embs'] for b in notnone_batches]
        jointsnamesembsbatchTensor = collate_tensors(jointsnamesembsbatch)
        cond['y'].update({'joints_names_embs': jointsnamesembsbatchTensor})
        
    if 'joints_relations' in notnone_batches[0]:
        jointsrelationsbatch = [b['joints_relations'] for b in notnone_batches]

    if 'graph_dist' in notnone_batches[0]:
        graphdistbatch = [b['graph_dist'] for b in notnone_batches]

    cond['y'].update({'joints_mask': jointsmaskbatchTensor})
    cond['y'].update({'n_joints': jointsnumbatchTensor})
    cond['y'].update({'joints_relations': torch.stack(jointsrelationsbatch)})
    cond['y'].update({'graph_dist': torch.stack(graphdistbatch)})

    if 'vertices' in notnone_batches[0]:
        verticesbatch = [b['vertices'] for b in notnone_batches]
        verticesbatchTensor = collate_tensors(verticesbatch)
        cond['y'].update({'vertices': verticesbatchTensor})

    if 'faces' in notnone_batches[0]:
        facesbatch = [b['faces'] for b in notnone_batches]
        facesbatchTensor = collate_tensors(facesbatch)
        cond['y'].update({'faces': facesbatchTensor})

    if 'skinning_weights' in notnone_batches[0]:
        skinningweightsbatch = [b['skinning_weights'] for b in notnone_batches]
        skinningweightsbatchTensor = collate_tensors(skinningweightsbatch)
        cond['y'].update({'skinning_weights': skinningweightsbatchTensor})

    if 'inverse_bind_matrices' in notnone_batches[0]:
        inversebindmatricesbatch = [b['inverse_bind_matrices'] for b in notnone_batches]
        inversebindmatricesbatchTensor = collate_tensors(inversebindmatricesbatch)
        cond['y'].update({'inverse_bind_matrices': inversebindmatricesbatchTensor})

    if 'tpos_joints_transforms' in notnone_batches[0]:
        bonetransformsbatch = [b['tpos_joints_transforms'] for b in notnone_batches]
        bonetransformsbatchTensor = collate_tensors(bonetransformsbatch)
        cond['y'].update({'tpos_joints_transforms': bonetransformsbatchTensor})
        
    if 'skinning_joints_indices' in notnone_batches[0]:
        skinningjointsindicesbatch = [b['skinning_joints_indices'] for b in notnone_batches]
        skinningjointsindicesbatchTensor = collate_tensors(skinningjointsindicesbatch)
        cond['y'].update({'skinning_joints_indices': skinningjointsindicesbatchTensor})
        
    if 'n_skinning_joints' in notnone_batches[0]:
        nskinningjointsbatch = [b['n_skinning_joints'] for b in notnone_batches]
        nskinningjointsbatchTensor = torch.as_tensor(nskinningjointsbatch)
        skinningjointsmaskbatchTensor = lengths_to_mask(nskinningjointsbatchTensor, skinningjointsindicesbatchTensor.shape[1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting
        cond['y'].update({'n_skinning_joints': nskinningjointsbatchTensor})
        cond['y'].update({'skinning_joints_mask': skinningjointsmaskbatchTensor})
       
    if 'vertices_target' in notnone_batches[0]:
        vertices_target_batch = [b['vertices_target'] for b in notnone_batches]
        vertices_target_batchTensor = collate_tensors(vertices_target_batch)
        cond['y'].update({'vertices_target': vertices_target_batchTensor})

    if 'vertex_area_weights' in notnone_batches[0]:
        vertex_area_weights_batch = [b['vertex_area_weights'] for b in notnone_batches]
        vertex_area_weights_batchTensor = collate_tensors(vertex_area_weights_batch)
        cond['y'].update({'vertex_area_weights': vertex_area_weights_batchTensor})
        
    if 'target_joints_transforms' in notnone_batches[0]:
        target_joints_transforms_batch = [b['target_joints_transforms'] for b in notnone_batches]
        target_joints_transforms_batchTensor = collate_tensors(target_joints_transforms_batch)
        cond['y'].update({'target_joints_transforms': target_joints_transforms_batchTensor})

    if 'n_vertices' in notnone_batches[0]:
        nverticesbatch = [b['n_vertices'] for b in notnone_batches]
        nverticesbatchTensor = torch.as_tensor(nverticesbatch)
        verticesmaskbatchTensor = lengths_to_mask(nverticesbatchTensor, verticesbatchTensor.shape[1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting
        cond['y'].update({'n_vertices': nverticesbatchTensor})
        cond['y'].update({'vertices_mask': verticesmaskbatchTensor})

    return motion, cond

""" recieves list of tuples of the form: 
 motion, m_length, parents, tpos_first_frame, temporal_mask, joints_graph_dist, joints_relations, object_type, joints_names_embs, vertices, faces, skinning_weights, vertices_target, vertex_area_weights, mean, std, max_joints
"""
def truebones_batch_collate(batch):
    max_joints = batch[0][-1]
    adapted_batch = []
    for b in batch:  
        max_len, n_joints, n_feats = b[0].shape
        tpos_first_frame = torch.zeros((max_joints, n_feats))
        tpos_first_frame[:n_joints] = torch.tensor(b[3])
        motion = torch.zeros((max_len, max_joints, n_feats)) # (frames, max_joints, feature_len) 
        motion[:, :b[0].shape[1], :] = torch.tensor(b[0])   

        joints_names_embs = torch.zeros((max_joints, b[8].shape[1]))
        joints_names_embs[:n_joints] = torch.tensor(b[8])

        n_joints = b[0].shape[1]
        temporal_mask = b[4][:max_len + 1, :max_len + 1].clone()
        padded_joints_relations =  create_padded_relation(b[6], max_joints, n_joints)
        padded_graph_dist =  create_padded_relation(b[5], max_joints, n_joints)
        object_type = b[7]
        parents = torch.zeros((max_joints,), dtype=torch.long) -2 # -1 for root, -2 for padding
        parents[:n_joints] = torch.tensor(b[2], dtype=torch.long)
        
        if len(b) > 9: # has vertices
            vertices = torch.tensor(b[9]).float()
            faces = torch.tensor(b[10]).to(torch.int32)
            skinning_weights = torch.zeros((vertices.shape[0], max_joints)).float()
            skinning_weights[:, :n_joints] = torch.tensor(b[11]).float()
            vertices_target = torch.tensor(b[12]).float()
            n_vertices = vertices.shape[0]
            assert vertices_target.shape[1] == n_vertices, f"vertices {vertices.shape} and vertices_target {vertices_target.shape} should have the same number of vertices"
            vertex_area_weights = torch.tensor(b[13]).float()
            mean = torch.zeros((max_joints, n_feats))
            mean[:n_joints] = torch.tensor(b[-3]).float()
            std = torch.ones((max_joints, n_feats))
            std[:n_joints] = torch.tensor(b[-2]).float()
            item = {
                'inp': motion.permute(1, 2, 0).float(), # [seqlen , J, 13] -> [J, 13,  seqlen]
                'n_joints': n_joints,
                'lengths': b[1],
                'parents': parents,
                'temporal_mask': temporal_mask,
                'crop_start_ind': 0, #dummy
                'graph_dist' : padded_graph_dist,
                'joints_relations':  padded_joints_relations,
                'object_type': object_type,
                'joints_names_embs': joints_names_embs,
                'tpos_first_frame': tpos_first_frame, 
                'vertices': vertices,
                'faces': faces,
                'skinning_weights': skinning_weights,
                'vertices_target': vertices_target,
                'vertex_area_weights': vertex_area_weights,
                'n_vertices': n_vertices,
                'mean': mean,
                'std': std,
            }
        else:
            mean = torch.zeros((max_joints, n_feats))
            mean[:n_joints] = torch.tensor(b[-3])
            std = torch.ones((max_joints, n_feats))
            std[:n_joints] = torch.tensor(b[-2])
            item = {
                'inp': motion.permute(1, 2, 0).float(), # [seqlen , J, 13] -> [J, 13,  seqlen]
                'n_joints': n_joints,
                'lengths': b[1],
                'parents': b[2],
                'temporal_mask': temporal_mask,
                'crop_start_ind': 0, #dummy
                'graph_dist' : padded_graph_dist,
                'joints_relations':  padded_joints_relations,
                'object_type': object_type,
                'joints_names_embs': joints_names_embs,
                'tpos_first_frame': tpos_first_frame, 
                'mean': mean,
                'std': std,
            }
            
        adapted_batch.append(item)

    return truebones_collate(adapted_batch)