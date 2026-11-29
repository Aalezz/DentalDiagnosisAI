import os, sys, time, json, math, csv, numpy as np, torch, cv2, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); torch.set_num_threads(2)
from dentaldx.landmarks import *
os.makedirs('outputs', exist_ok=True)
D = os.environ.get('CEPH_DATA', 'data/isbi2015')  # contains cepha400/cepha400/*.jpg and the *_senior.csv files
ann = {}
for f in ['train_senior.csv', 'test1_senior.csv', 'test2_senior.csv']:
    for r in csv.DictReader(open(f'{D}/{f}')):
        ann[r['image_path']] = np.array([[float(r[f'{i}_x']), float(r[f'{i}_y'])] for i in range(1, 20)])
ids = sorted(ann)                      # 001..400
split = {'train': ids[:270], 'val': ids[270:300], 'test': ids[300:]}
json.dump(split, open('outputs/ceph_split.json', 'w'))
def load(i):
    g = cv2.imread(f'{D}/cepha400/cepha400/{i}', cv2.IMREAD_GRAYSCALE)
    H, W = g.shape; s = 1.15
    big = cv2.resize(g, (int(IN_W * s), int(IN_H * s)), interpolation=cv2.INTER_AREA)
    return big, ann[i] * np.array([big.shape[1] / W, big.shape[0] / H]), np.array([W / IN_W, H / IN_H])
cache = {i: load(i) for s in split.values() for i in s}
print('loaded', len(cache), flush=True)
hh, ww = IN_H // STRIDE, IN_W // STRIDE
gy, gx = np.mgrid[0:hh, 0:ww].astype(np.float32)
def heat(pts, sigma=2.0):
    p = (pts + 0.5) / STRIDE - 0.5
    return np.stack([np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * sigma ** 2)) for x, y in p])
clahe = cv2.createCLAHE(2.0, (8, 8))
def sample(i, aug):
    big, pts, _ = cache[i]; bh, bw = big.shape
    if aug:
        ang = random.uniform(-8, 8); sc = random.uniform(0.88, 1.12) * IN_W / bw * 1.0
        cx, cy = bw / 2 + random.uniform(-20, 20), bh / 2 + random.uniform(-20, 20)
    else:
        ang, sc, cx, cy = 0, IN_W / bw, bw / 2, bh / 2
    M = cv2.getRotationMatrix2D((cx, cy), ang, sc); M[0, 2] += IN_W / 2 - cx; M[1, 2] += IN_H / 2 - cy
    if not aug:   # plain resize so eval matches inference preprocessing exactly
        M = np.array([[IN_W / bw, 0, 0], [0, IN_H / bh, 0]], np.float64)
    img = cv2.warpAffine(big, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderValue=0)
    p = pts @ M[:, :2].T + M[:, 2]
    img = clahe.apply(img).astype(np.float32) / 255
    if aug:
        img = np.clip((img - 0.5) * random.uniform(0.8, 1.25) + 0.5 + random.uniform(-0.08, 0.08), 0, 1) ** random.uniform(0.8, 1.25)
    x = torch.from_numpy((img - 0.45) / 0.25)[None].repeat(3, 1, 1)
    return x, torch.from_numpy(heat(p)), p
model = LandmarkNet(encoder_weights='pretrained/resnet34-43635321.pth')
EP = int(sys.argv[1]); BS = 4
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
steps = EP * math.ceil(len(split['train']) / BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
def evaluate(names):
    model.eval(); errs = []
    with torch.no_grad():
        for i in names:
            g = cv2.imread(f'{D}/cepha400/cepha400/{i}', cv2.IMREAD_GRAYSCALE)
            pts, _ = predict(model, g)
            errs.append(np.linalg.norm(pts - ann[i], axis=1) * 0.1)   # 0.1 mm / pixel
    model.train(); return np.array(errs)
best = 1e9
for ep in range(EP):
    t = time.time(); random.shuffle(split['train']); L = 0
    for b in range(0, len(split['train']), BS):
        xs, hs, _ = zip(*[sample(i, True) for i in split['train'][b:b + BS]])
        out = model(torch.stack(xs)); tgt = torch.stack(hs)
        loss = (((out - tgt) ** 2) * (1 + 9 * tgt)).mean() * 100
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L += loss.item()
    e = evaluate(split['val']); mre = e.mean()
    if mre < best: best = mre; torch.save(model.state_dict(), 'outputs/ceph_best.pt')
    print(f'ep {ep+1}/{EP} loss {L:.2f} val MRE {mre:.2f}mm SDR2 {(e<2).mean()*100:.1f}% best {best:.2f} {time.time()-t:.0f}s', flush=True)
model.load_state_dict(torch.load('outputs/ceph_best.pt'))
e = evaluate(split['test'])
rep = {'test_images': len(split['test']), 'MRE_mm': float(e.mean()), 'SD_mm': float(e.std()),
       **{f'SDR_{t}mm': float((e < t).mean() * 100) for t in (2, 2.5, 3, 4)},
       'per_landmark_MRE_mm': {LANDMARKS[k]: round(float(e[:, k].mean()), 2) for k in range(19)}}
print(json.dumps(rep, indent=1)); json.dump(rep, open('outputs/ceph_metrics.json', 'w'), indent=1)
np.save('outputs/ceph_test_errs.npy', e)
