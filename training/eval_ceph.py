import os, sys, json, csv, numpy as np, torch, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); torch.set_num_threads(2)
from dentaldx.landmarks import *
from dentaldx.ortho import measure, skeletal_class, vertical_pattern
D = os.environ.get('CEPH_DATA', 'data/isbi2015')  # contains cepha400/cepha400/*.jpg and the *_senior.csv files
ann = {}
for f in ['train_senior.csv', 'test1_senior.csv', 'test2_senior.csv']:
    for r in csv.DictReader(open(f'{D}/{f}')):
        ann[r['image_path']] = np.array([[float(r[f'{i}_x']), float(r[f'{i}_y'])] for i in range(1, 20)])
split = json.load(open('outputs/ceph_split.json'))
c = LandmarkNet(); c.load_state_dict(torch.load('outputs/ceph_best.pt')); c.eval()
r = RefineNet(); r.load_state_dict(torch.load('outputs/refine_best.pt')); r.eval()
E0, E1, M = [], [], []
for i in split['test']:
    g = cv2.imread(f'{D}/cepha400/cepha400/{i}', cv2.IMREAD_GRAYSCALE)
    p0, _ = predict(c, g); p1, _ = refine(r, g, p0)
    E0.append(np.linalg.norm(p0 - ann[i], axis=1) * 0.1); E1.append(np.linalg.norm(p1 - ann[i], axis=1) * 0.1)
    M.append((measure(p1), measure(ann[i])))
E0, E1 = np.array(E0), np.array(E1)
keys = list(M[0][0])
rep = {'test_images': len(split['test']), 'test_set': 'ISBI 2015 Test2 (images 301-400), never used in training',
       'stage1_MRE_mm': float(E0.mean()), 'MRE_mm': float(E1.mean()), 'SD_mm': float(E1.std()),
       **{f'SDR_{t}mm_%': round(float((E1 < t).mean() * 100), 1) for t in (2, 2.5, 3, 4)},
       'per_landmark_MRE_mm': {LANDMARKS[k]: round(float(E1[:, k].mean()), 2) for k in range(19)},
       'measurement_mean_abs_error': {k: round(float(np.mean([abs(a[k] - b[k]) for a, b in M])), 2) for k in keys},
       'skeletal_class_agreement_%': round(100 * np.mean([skeletal_class(a['ANB']) == skeletal_class(b['ANB']) for a, b in M]), 1),
       'vertical_pattern_agreement_%': round(100 * np.mean([vertical_pattern(a['FMA']) == vertical_pattern(b['FMA']) for a, b in M]), 1)}
print(json.dumps(rep, indent=1)); json.dump(rep, open('outputs/ceph_metrics.json', 'w'), indent=1)
