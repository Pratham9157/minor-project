import sys, numpy as np
sys.path.insert(0, '.')
from footcore.preprocess import process_recording
from footcore.config import AcquisitionConfig, CADWALK
from footcore.io import load_nifti
np.set_printoptions(linewidth=200)
def show(s, name):
    print('==', name, 'stance', s.stance_frames, 'T=%.2fs'%s.stance_time_s, 'L=%.0fmm W=%.0fmm FF=%.0f HW=%.0f'%(s.foot_length_mm,s.foot_width_mm,s.forefoot_width_mm,s.heel_width_mm),
          'angle %.0f'%s.angle_deg, 'medconf %.2f'%s.medial_confidence, 'cross', round(s.qc['chirality_cross'],2), 'peak max %.0f'%s.peak.max())
    print('   qc', {k:v for k,v in s.qc.items() if k not in ('chirality_cross',)})
    pk=s.peak
    for r in range(pk.shape[0]-1, -1, -3):   # toes on top
        print('   '+''.join(' ' if x<=0 else '.:-=+*#%@'[min(8,int(x/pk.max()*9))] for x in pk[r]))
    print('   cop u start/end %.2f %.2f  v mean %.2f'%(np.nanmin(s.cop_uv[:,0]), np.nanmax(s.cop_uv[:,0]), np.nanmean(s.cop_uv[:,1])))
A=np.load('data_local/sir_sample_left.npy')
show(process_recording(A, AcquisitionConfig(), side_label='L'), 'sir left')
r=load_nifti('../dataset testing/cad_walk/HealthyControls/C01/left_foot_trial_01.nii')
show(process_recording(r.frames, CADWALK, side_label='L'), 'cad C01 left')
r=load_nifti('../dataset testing/cad_walk/HealthyControls/C01/right_foot_trial_01.nii')
show(process_recording(r.frames, CADWALK, side_label='R'), 'cad C01 right')
