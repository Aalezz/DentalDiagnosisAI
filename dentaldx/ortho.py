"""Cephalometric measurements and interpretation from the 19 ISBI landmarks.

All angles are in degrees. Distances need the image's pixel size (mm per pixel);
the ISBI 2015 images are 0.1 mm/pixel.
"""
import numpy as np
from .landmarks import SHORT

IDX = {s: i for i, s in enumerate(SHORT)}

def _p(P, name): return np.asarray(P[IDX[name]], float)

def angle_at(P, a, vertex, b):
    v1, v2 = _p(P, a) - _p(P, vertex), _p(P, b) - _p(P, vertex)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))))

def line_angle(P, a1, a2, b1, b2):
    v1, v2 = _p(P, a2) - _p(P, a1), _p(P, b2) - _p(P, b1)
    ang = abs(np.degrees(np.arctan2(v1[1], v1[0]) - np.arctan2(v2[1], v2[0]))) % 180
    return float(min(ang, 180 - ang))

def dist(P, a, b, mm): return float(np.linalg.norm(_p(P, a) - _p(P, b)) * mm)

def signed_to_line(P, pt, l1, l2, mm, toward):
    """Perpendicular distance of pt from line l1-l2; positive on the side of `toward` vector."""
    a, b, p = _p(P, l1), _p(P, l2), _p(P, pt)
    d = b - a; n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    if n @ toward < 0: n = -n
    return float((p - a) @ n * mm)

def measure(P, mm_per_px=0.1):
    P = np.asarray(P, float)
    fwd = _p(P, 'Or') - _p(P, 'Po'); fwd /= np.linalg.norm(fwd)            # Frankfort horizontal, facing forward
    down = np.array([-fwd[1], fwd[0]])
    if down @ (_p(P, 'Me') - _p(P, 'N')) < 0: down = -down
    sna, snb = angle_at(P, 'S', 'N', 'A'), angle_at(P, 'S', 'N', 'B')
    u1, l1 = _p(P, 'U1'), _p(P, 'L1')
    return {
        'SNA': sna, 'SNB': snb, 'ANB': sna - snb,
        'FMA': line_angle(P, 'Po', 'Or', 'Go', 'Me'),
        'SN-MP': line_angle(P, 'S', 'N', 'Go', 'Me'),
        'Gonial angle': angle_at(P, 'Ar', 'Go', 'Me'),
        'FHI (S-Go / N-Me)': dist(P, 'S', 'Go', 1) / dist(P, 'N', 'Me', 1),
        'Overjet (mm)': float((u1 - l1) @ fwd * mm_per_px),
        'Overbite (mm)': float((u1 - l1) @ down * mm_per_px),
        'Upper lip to Sn-Pog\' (mm)': signed_to_line(P, 'UL', 'Sn', "Pog'", mm_per_px, fwd),
        'Lower lip to Sn-Pog\' (mm)': signed_to_line(P, 'LL', 'Sn', "Pog'", mm_per_px, fwd),
        'Anterior face height N-Me (mm)': dist(P, 'N', 'Me', mm_per_px),
    }

# name: (norm mean, tolerance, low label, high label)  -- Steiner, Tweed, Jarabak, Burstone norms (adult Caucasian)
NORMS = {
    'SNA': (82, 2, 'Retrusive maxilla', 'Protrusive maxilla'),
    'SNB': (80, 2, 'Retrusive mandible', 'Protrusive mandible'),
    'ANB': (2, 2, 'Class III skeletal tendency', 'Class II skeletal tendency'),
    'FMA': (25, 5, 'Low angle (horizontal grower)', 'High angle (vertical grower)'),
    'SN-MP': (32, 5, 'Low angle', 'High angle'),
    'Gonial angle': (130, 7, 'Small gonial angle', 'Large gonial angle'),
    'FHI (S-Go / N-Me)': (0.70, 0.05, 'Long-face (vertical) tendency', 'Short-face (horizontal) tendency'),
    'Overjet (mm)': (2.5, 1.5, 'Reduced / reverse overjet', 'Increased overjet'),
    'Overbite (mm)': (2.5, 1.5, 'Reduced overbite / open bite tendency', 'Deep bite'),
    'Upper lip to Sn-Pog\' (mm)': (3.5, 1.4, 'Retrusive upper lip', 'Protrusive upper lip'),
    'Lower lip to Sn-Pog\' (mm)': (2.2, 1.6, 'Retrusive lower lip', 'Protrusive lower lip'),
}

def interpret(m):
    rows = []
    for k, v in m.items():
        if k in NORMS:
            mu, tol, lo, hi = NORMS[k]
            status = 'Within norm' if abs(v - mu) <= tol else (lo if v < mu else hi)
            rows.append((k, v, f'{mu} ± {tol}', status))
        else:
            rows.append((k, v, '—', ''))
    return rows

def skeletal_class(anb):
    if anb > 4: return 'Class II'
    if anb < 0: return 'Class III'
    return 'Class I'

def vertical_pattern(fma):
    if fma > 30: return 'Hyperdivergent (high angle)'
    if fma < 20: return 'Hypodivergent (low angle)'
    return 'Normodivergent'

def considerations(m, growing=None):
    """General orthodontic considerations to discuss -- not a treatment plan."""
    out = []
    cls, anb = skeletal_class(m['ANB']), m['ANB']
    if cls == 'Class II':
        src = 'mandibular retrusion' if m['SNB'] < 78 else ('maxillary protrusion' if m['SNA'] > 84 else 'combined jaw relationship')
        out.append(f'Skeletal Class II (ANB {anb:.1f}°), mainly {src}.')
        if growing is True:
            out.append('Growing patient: growth modification (functional appliance such as Twin Block/Herbst, or headgear) may be considered.')
        elif growing is False:
            out.append('Non-growing patient: dental camouflage (e.g. upper premolar extractions) or orthognathic surgery evaluation, depending on severity and facial goals.')
        else:
            out.append('Options depend on growth status: growth modification if growing; camouflage or surgical evaluation if not.')
    elif cls == 'Class III':
        out.append(f'Skeletal Class III (ANB {anb:.1f}°).')
        if growing is True:
            out.append('Growing patient: early maxillary protraction (face mask, with or without expansion) may be considered; monitor mandibular growth.')
        elif growing is False:
            out.append('Non-growing patient: camouflage for mild cases; orthognathic surgery evaluation for moderate to severe discrepancy.')
        else:
            out.append('Options depend on growth status: maxillary protraction if growing; camouflage or surgery if not.')
    else:
        out.append(f'Skeletal Class I jaw relationship (ANB {anb:.1f}°); treatment focus is usually dental (crowding, spacing, alignment).')
    if m['FMA'] > 30:
        out.append('High mandibular plane angle: favour vertical control mechanics; avoid extrusive mechanics.')
    elif m['FMA'] < 20:
        out.append('Low mandibular plane angle: deep-bite tendency; bite opening may need attention.')
    if m['Overjet (mm)'] > 4: out.append(f'Increased overjet ({m["Overjet (mm)"]:.1f} mm): higher risk of incisor trauma.')
    if m['Overjet (mm)'] < 0: out.append(f'Reverse overjet ({m["Overjet (mm)"]:.1f} mm): anterior crossbite.')
    if m['Overbite (mm)'] < 0: out.append(f'Anterior open bite ({m["Overbite (mm)"]:.1f} mm): check habits (tongue thrust, digit sucking) and airway.')
    if m['Overbite (mm)'] > 4: out.append(f'Deep overbite ({m["Overbite (mm)"]:.1f} mm).')
    return out
