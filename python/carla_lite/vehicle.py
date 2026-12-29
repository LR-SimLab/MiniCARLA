"""Map the identifiable fields from a CARLA 0.9.15 vehicle dump to a reduced profile."""
import numpy as np


def axle_distances(p, wheelbase):
    # COMNudge is relative to the unknown UE asset COM. An optional fitted
    # longitudinal displacement from the axle midpoint is kept separate.
    offset=float(p.get('effective_cg_forward_m',0.))
    if not np.isfinite(offset) or abs(offset)>=wheelbase*.5:
        raise ValueError('Effective CG must lie inside the wheelbase')
    return wheelbase*.5-offset,wheelbase*.5+offset


def from_export(data):
    if data.get('format')!='carla-lite.vehicle.1':
        raise ValueError('Unsupported vehicle export')
    p=data['physics_control']
    wheels=p['wheels']
    if len(wheels)!=4 or not p['use_gear_autobox']:
        raise ValueError('Expected automatic four-wheel vehicle')
    pos=np.asarray([w['position'] for w in wheels])*.01
    wheelbase=np.linalg.norm(pos[:2].mean(0)-pos[2:].mean(0))
    track=np.linalg.norm(pos[::2]-pos[1::2],axis=1).mean()
    torque=np.array(p['torque_curve'])
    steer=np.array(p['steering_curve'])
    gears=[g['ratio'] for g in p['forward_gears']]
    if not 1<=len(gears)<=12:
        raise ValueError('Expected 1 to 12 gears')
    # API COM nudge alone cannot identify the mass distribution. Match the SDK reference assumptions.
    front,rear=axle_distances(p,wheelbase)
    cg_height=.55
    if 'cooked_body' in data:
        body=data['cooked_body']
        centers=np.asarray(body['wheel_centers_m'],dtype=float)
        cg=np.asarray(body['com_m'],dtype=float)
        tensor=np.asarray(body['tensor_kg_m2'],dtype=float)
        if (centers.shape!=(4,3) or cg.shape!=(3,) or tensor.shape!=(3,3) or
                not np.isfinite(tensor).all() or np.linalg.eigvalsh(tensor).min()<=0):
            raise ValueError("Invalid cooked body")
        front=centers[:2,0].mean()-cg[0]
        rear=cg[0]-centers[2:,0].mean()
        track=centers[1::2,1].mean()-centers[::2,1].mean()
        cg_height=cg[2]
    peak=torque[:,1].max()
    box=data['bounding_box']['extent']
    length,width,height=np.asarray(box)*2
    inertia=p['mass']/12
    radius=np.mean([w['radius'] for w in wheels])*.01
    moments=(np.diag(tensor) if 'cooked_body' in data else
             inertia*np.array([width**2+height**2,length**2+height**2,length**2+width**2]))
    return dict(ix=moments[0],iy=moments[1],iz=moments[2],wheel_moi=10*radius**2,front_split=.45,
                cg_height=cg_height,spring=35000.,damper=4500.,compression=.25,droop=.12,rolling=0.,
                long_per_g=np.mean([w['long_stiff_value'] for w in wheels]),
                lat_y=np.mean([w['lat_stiff_value'] for w in wheels]),
                lat_x=np.mean([w['lat_stiff_max_load'] for w in wheels]),
                grip=np.mean([w['tire_friction'] for w in wheels]),
                mass=p['mass'],engine_moi=p['moi'],peak=peak,max_rpm=p['max_rpm'],
                clutch=p['clutch_strength'],final_ratio=p['final_ratio'],shift_time=p['gear_switch_time'],
                gears=gears,torque=np.interp(np.linspace(0,p['max_rpm'],5),*torque.T)/peak,
                steering=np.interp(np.linspace(0,45*3.6,4),*steer.T),
                air_area=p['drag_coefficient']*4*box[1]*box[2],
                radius=np.mean([w['radius'] for w in wheels])*.01,
                max_steer=np.deg2rad(max(w['max_steer_angle'] for w in wheels)),
                brake_torque=wheels[0]['max_brake_torque'],
                front=front,rear=rear,half_track=track*.5)



def calibration(p):
    # Keep each raw curve's original abscissas. Zero count selects a uniform-grid profile.
    if p is None:
        return [0.12]*3+[.65,0.,0.]+[.86]*12+[.32]*12+[0.]*32+[2.,0.]
    def curve(name):
        a=np.asarray(p[name],dtype=np.float32)
        if not 1<=len(a)<=8 or a.shape!=(len(a),2) or np.any(np.diff(a[:,0])<=0):
            raise ValueError(f'Invalid {name}')
        return np.pad(a,((0,8-len(a)),(0,0))).ravel().tolist()
    def thresholds(key):
        vals=[g[key] for g in p['forward_gears']]
        if not all(0<=x<=1 for x in vals):
            raise ValueError(f'Invalid {key}')
        return vals+[0.]*(12-len(vals))
    wheels=p['wheels']
    ratio=wheels[2]['max_brake_torque']/max(.001,wheels[0]['max_brake_torque'])
    return [p['damping_rate_full_throttle'],p['damping_rate_zero_throttle_clutch_engaged'],
            p['damping_rate_zero_throttle_clutch_disengaged'],ratio,len(p['torque_curve']),
            len(p['steering_curve']),*thresholds('up_ratio'),*thresholds('down_ratio'),
            *curve('torque_curve'),*curve('steering_curve'),p.get('auto_box_latency_s',2.),
            p.get('neutral_settle_s',0.)]
