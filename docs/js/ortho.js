// Cephalometric measurements, diagnosis and treatment considerations.
// Measurements mirror dentaldx/ortho.py. The treatment text is general orthodontic guidance for
// the treating orthodontist to weigh, not a prescription.
import { SHORT } from './ceph-core.js';

const I = Object.fromEntries(SHORT.map((s, i) => [s, i]));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const len = a => Math.hypot(a[0], a[1]);
const deg = r => r * 180 / Math.PI;

export function measure(P, mm = 0.1) {
  const p = n => P[I[n]];
  const angleAt = (a, v, b) => { const v1 = sub(p(a), p(v)), v2 = sub(p(b), p(v)); return deg(Math.acos(Math.max(-1, Math.min(1, dot(v1, v2) / (len(v1) * len(v2)))))); };
  const lineAngle = (a1, a2, b1, b2) => {
    const v1 = sub(p(a2), p(a1)), v2 = sub(p(b2), p(b1));
    const a = Math.abs(deg(Math.atan2(v1[1], v1[0]) - Math.atan2(v2[1], v2[0]))) % 180; return Math.min(a, 180 - a);
  };
  const dist = (a, b) => len(sub(p(a), p(b)));
  let fwd = sub(p('Or'), p('Po')); fwd = [fwd[0] / len(fwd), fwd[1] / len(fwd)];
  let down = [-fwd[1], fwd[0]]; if (dot(down, sub(p('Me'), p('N'))) < 0) down = [-down[0], -down[1]];
  const toLine = (pt, l1, l2) => {
    const d = sub(p(l2), p(l1)); let n = [-d[1] / len(d), d[0] / len(d)]; if (dot(n, fwd) < 0) n = [-n[0], -n[1]];
    return dot(sub(p(pt), p(l1)), n) * mm;
  };
  const sna = angleAt('S', 'N', 'A'), snb = angleAt('S', 'N', 'B'), ui = sub(p('U1'), p('L1'));
  return {
    SNA: sna, SNB: snb, ANB: sna - snb,
    FMA: lineAngle('Po', 'Or', 'Go', 'Me'),
    'SN-MP': lineAngle('S', 'N', 'Go', 'Me'),
    'Gonial angle': angleAt('Ar', 'Go', 'Me'),
    FHI: dist('S', 'Go') / dist('N', 'Me'),
    Overjet: dot(ui, fwd) * mm,
    Overbite: dot(ui, down) * mm,
    'Upper lip': toLine('UL', 'Sn', "Pog'"),
    'Lower lip': toLine('LL', 'Sn', "Pog'"),
    'N-Me': dist('N', 'Me') * mm,
  };
}

// key: [label, unit, mean, tolerance, low meaning, high meaning, depends on landmarks]
export const NORMS = {
  SNA: ['SNA', '°', 82, 2, 'Retrusive maxilla', 'Protrusive maxilla'],
  SNB: ['SNB', '°', 80, 2, 'Retrusive mandible', 'Protrusive mandible'],
  ANB: ['ANB', '°', 2, 2, 'Class III tendency', 'Class II tendency'],
  FMA: ['FMA (Frankfort–mandibular plane)', '°', 25, 5, 'Low angle', 'High angle'],
  'SN-MP': ['SN–mandibular plane', '°', 32, 5, 'Low angle', 'High angle'],
  'Gonial angle': ['Gonial angle (Ar-Go-Me)', '°', 130, 7, 'Closed gonial angle', 'Open gonial angle'],
  FHI: ['Facial height index (S-Go/N-Me)', '', 0.70, 0.05, 'Long-face tendency', 'Short-face tendency'],
  Overjet: ['Overjet', 'mm', 2.5, 1.5, 'Reduced / reverse overjet', 'Increased overjet'],
  Overbite: ['Overbite', 'mm', 2.5, 1.5, 'Reduced overbite / open bite', 'Deep bite'],
  'Upper lip': ["Upper lip to Sn–Pog' line", 'mm', 3.5, 1.4, 'Retrusive upper lip', 'Protrusive upper lip'],
  'Lower lip': ["Lower lip to Sn–Pog' line", 'mm', 2.2, 1.6, 'Retrusive lower lip', 'Protrusive lower lip'],
  'N-Me': ['Anterior face height (N-Me)', 'mm', null, null, '', ''],
};

export function table(m) {
  return Object.entries(NORMS).map(([k, [label, unit, mu, tol, lo, hi]]) => {
    const v = m[k]; let status = '', flag = 'ok';
    if (mu !== null) { if (Math.abs(v - mu) <= tol) status = 'Within norm'; else { status = v < mu ? lo : hi; flag = Math.abs(v - mu) > 2 * tol ? 'high' : 'mild'; } }
    return { key: k, label, unit, value: v, norm: mu === null ? '—' : `${mu} ± ${tol}${unit === '°' ? '°' : unit ? ' ' + unit : ''}`, status, flag };
  });
}

export function skeletalClass(anb) { return anb > 4 ? 'Class II' : anb < 0 ? 'Class III' : 'Class I'; }
function severity(anb) {
  if (anb > 4) return anb > 8 ? 'severe' : anb > 6 ? 'moderate' : 'mild';
  if (anb < 0) return anb < -4 ? 'severe' : anb < -2 ? 'moderate' : 'mild';
  return null;
}
export function verticalPattern(fma) { return fma > 30 ? 'Hyperdivergent (high angle)' : fma < 20 ? 'Hypodivergent (low angle)' : 'Normodivergent'; }

/** growth: 'growing' | 'adult' | 'unknown' */
export function diagnose(m, growth = 'unknown') {
  const cls = skeletalClass(m.ANB), sev = severity(m.ANB), vert = verticalPattern(m.FMA);
  const problems = [], goals = [], options = [], extra = [];
  const f = (v, d = 1) => v.toFixed(d);

  // ---- antero-posterior ----
  if (cls === 'Class II') {
    const cause = m.SNB < 78 && m.SNA > 84 ? 'maxillary protrusion and mandibular retrusion'
      : m.SNB < 78 ? 'mandibular retrusion' : m.SNA > 84 ? 'maxillary protrusion' : 'the relationship between the jaws';
    problems.push(`Skeletal Class II, ${sev} (ANB ${f(m.ANB)}°), mainly due to ${cause}.`);
    goals.push('Reduce the skeletal/dental Class II discrepancy and achieve Class I canine and molar relationships.');
    if (growth === 'growing') {
      options.push({ title: 'Growth modification (phase 1)', text: m.SNB < 78
        ? 'Functional appliance to encourage mandibular advancement (Twin Block or Herbst), ideally around the pubertal growth spurt (check CVM stage).'
        : 'Headgear (cervical or high-pull, chosen by vertical pattern) to restrain maxillary growth.', time: '9–15 months' });
      options.push({ title: 'Comprehensive fixed appliances / aligners (phase 2)', text: 'Detail the occlusion after growth modification.', time: '12–24 months' });
    } else {
      if (sev !== 'severe') options.push({ title: 'Orthodontic camouflage', text: 'Fixed appliances or aligners with Class II mechanics: upper premolar extractions, or molar distalisation with TADs, and/or Class II elastics. Check the effect on lip profile first.', time: '18–30 months' });
      options.push({ title: sev === 'severe' ? 'Orthognathic surgery (recommended to evaluate)' : 'Orthognathic surgery (if facial aesthetics are a priority)', text: 'Pre-surgical orthodontics to decompensate, then mandibular advancement (BSSO) ± genioplasty, or maxillary surgery as indicated. Refer to a maxillofacial surgeon.', time: '18–30 months total' });
      if (growth === 'unknown') extra.push('Growth status is unknown. If the patient is still growing, growth modification (functional appliance or headgear) becomes the first option. Check CVM stage or hand-wrist maturity.');
    }
  } else if (cls === 'Class III') {
    problems.push(`Skeletal Class III, ${sev} (ANB ${f(m.ANB)}°)${m.SNA < 80 ? ', with maxillary retrusion' : ''}${m.SNB > 82 ? ', with mandibular prognathism' : ''}.`);
    goals.push('Correct the anterior crossbite/reverse overjet and improve the jaw relationship.');
    if (growth === 'growing') {
      options.push({ title: 'Early maxillary protraction', text: 'Face mask ± rapid maxillary expansion, most effective before about age 10; or bone-anchored maxillary protraction (miniplates + Class III elastics) in older children.', time: '9–12 months' });
      options.push({ title: 'Monitor growth', text: 'Mandibular growth can continue into the late teens; a definitive plan (camouflage vs surgery) may need to wait until growth finishes.', time: 'Until growth ends' });
    } else {
      if (sev !== 'severe') options.push({ title: 'Orthodontic camouflage', text: 'Fixed appliances or aligners with Class III elastics, lower incisor retraction (lower premolar extractions or distalisation with TADs). Limited by lower incisor inclination and periodontal support.', time: '18–30 months' });
      options.push({ title: sev === 'severe' ? 'Orthognathic surgery (recommended to evaluate)' : 'Orthognathic surgery (alternative)', text: 'Pre-surgical decompensation, then maxillary advancement (Le Fort I) and/or mandibular setback. Refer to a maxillofacial surgeon.', time: '18–30 months total' });
      if (growth === 'unknown') extra.push('Growth status is unknown. In a growing patient, early maxillary protraction would be the first option.');
    }
  } else {
    problems.push(`Skeletal Class I jaw relationship (ANB ${f(m.ANB)}°).`);
    goals.push('Treat the dental problems (crowding, spacing, rotations, incisor position) within the existing skeletal pattern.');
    const protrusive = m['Upper lip'] > 6 && m['Lower lip'] > 5;
    options.push({ title: protrusive ? 'Comprehensive treatment, extraction considered' : 'Comprehensive treatment (fixed appliances or clear aligners)', text: protrusive
      ? 'The lips are protrusive. If there is also crowding or bimaxillary dental protrusion, four-premolar extractions to retract the incisors may improve the profile.'
      : 'Align and level the arches. Extraction vs non-extraction depends on crowding (measure on models or intraoral scan) and incisor position.', time: '12–24 months' });
  }
  // ---- vertical ----
  if (m.FMA > 30) {
    problems.push(`Hyperdivergent (high-angle) vertical pattern (FMA ${f(m.FMA)}°, SN-MP ${f(m['SN-MP'])}°).`);
    goals.push('Control the vertical dimension (avoid bite opening).');
    extra.push('High angle: use vertical control (high-pull headgear, TADs for molar intrusion, posterior bite blocks). Avoid extrusive mechanics and long-term Class II elastics. Extraction mechanics may help close the mandibular plane slightly.');
  } else if (m.FMA < 20) {
    problems.push(`Hypodivergent (low-angle) vertical pattern (FMA ${f(m.FMA)}°).`);
    extra.push('Low angle: deep-bite tendency and strong musculature. Favour non-extraction where possible; bite opening may need incisor intrusion and levelling of the curve of Spee.');
  }
  // ---- incisors ----
  if (m.Overjet > 4) { problems.push(`Increased overjet (${f(m.Overjet)} mm).`); extra.push('Increased overjet raises the risk of incisor trauma, especially in children: consider earlier treatment.'); }
  if (m.Overjet < 0) problems.push(`Reverse overjet / anterior crossbite (${f(m.Overjet)} mm).`);
  if (m.Overbite < 0) { problems.push(`Anterior open bite (${f(m.Overbite)} mm).`); extra.push('Open bite: check for habits (tongue thrust, digit sucking, mouth breathing) and airway. Options include habit appliances, molar intrusion with TADs, or surgical posterior maxillary impaction in severe skeletal cases. Relapse risk is high; plan long-term retention.'); }
  if (m.Overbite > 4) { problems.push(`Deep overbite (${f(m.Overbite)} mm).`); extra.push('Deep bite: levelling with incisor intrusion (utility arch, intrusion arch, aligner attachments) or anterior bite turbos; check for palatal impingement.'); }
  // ---- soft tissue ----
  if (m['Upper lip'] > 4.9 || m['Lower lip'] > 3.8) problems.push(`Protrusive lips relative to the Sn–Pog' line (upper ${f(m['Upper lip'])} mm, lower ${f(m['Lower lip'])} mm).`);
  else if (m['Upper lip'] < 2.1 && m['Lower lip'] < 0.6) problems.push('Retrusive lips: avoid incisor retraction (non-extraction approach is usually preferred).');

  const duration = options.length ? options[0].time : '';
  const retention = 'Retention: bonded lingual retainers and/or removable retainers (night-time), long term.' + (m.Overbite < 0 || cls !== 'Class I' ? ' Higher relapse risk for this pattern: plan longer retention and follow-up.' : '');
  const records = 'Before finalising the plan: clinical exam, extra- and intraoral photos, study models or intraoral scan (crowding and Bolton analysis), panoramic X-ray (missing, impacted or unerupted teeth, root health), TMJ and periodontal assessment.';
  return { skeletalClass: cls, severity: sev, vertical: vert, problems, goals, options, notes: extra, retention, records, duration };
}
