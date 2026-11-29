// Cephalometric measurements, diagnosis and treatment considerations (English + Arabic).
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

// key: [label {en,ar}, unit, mean, tolerance, low meaning {en,ar}, high meaning {en,ar}]
const B = (en, ar) => ({ en, ar });
export const NORMS = {
  SNA: [B('SNA', 'SNA'), '°', 82, 2, B('Retrusive maxilla', 'تراجع الفك العلوي'), B('Protrusive maxilla', 'بروز الفك العلوي')],
  SNB: [B('SNB', 'SNB'), '°', 80, 2, B('Retrusive mandible', 'تراجع الفك السفلي'), B('Protrusive mandible', 'بروز الفك السفلي')],
  ANB: [B('ANB', 'ANB'), '°', 2, 2, B('Class III tendency', 'ميل للصنف الثالث'), B('Class II tendency', 'ميل للصنف الثاني')],
  FMA: [B('FMA (Frankfort–mandibular plane)', 'FMA (فرانكفورت – المستوى الفكي)'), '°', 25, 5, B('Low angle', 'زاوية منخفضة'), B('High angle', 'زاوية مرتفعة')],
  'SN-MP': [B('SN–mandibular plane', 'SN – المستوى الفكي السفلي'), '°', 32, 5, B('Low angle', 'زاوية منخفضة'), B('High angle', 'زاوية مرتفعة')],
  'Gonial angle': [B('Gonial angle (Ar-Go-Me)', 'زاوية الفك (Ar-Go-Me)'), '°', 130, 7, B('Closed gonial angle', 'زاوية فك مغلقة'), B('Open gonial angle', 'زاوية فك مفتوحة')],
  FHI: [B('Facial height index (S-Go/N-Me)', 'مؤشر ارتفاع الوجه (S-Go/N-Me)'), '', 0.70, 0.05, B('Long-face tendency', 'ميل لوجه طويل'), B('Short-face tendency', 'ميل لوجه قصير')],
  Overjet: [B('Overjet', 'البروز الأفقي (Overjet)'), 'mm', 2.5, 1.5, B('Reduced / reverse overjet', 'بروز أفقي ناقص / معكوس'), B('Increased overjet', 'بروز أفقي زائد')],
  Overbite: [B('Overbite', 'العضة العمودية (Overbite)'), 'mm', 2.5, 1.5, B('Reduced overbite / open bite', 'عضة ناقصة / مفتوحة'), B('Deep bite', 'عضة عميقة')],
  'Upper lip': [B("Upper lip to Sn–Pog' line", "الشفة العليا إلى خط Sn–Pog'"), 'mm', 3.5, 1.4, B('Retrusive upper lip', 'تراجع الشفة العليا'), B('Protrusive upper lip', 'بروز الشفة العليا')],
  'Lower lip': [B("Lower lip to Sn–Pog' line", "الشفة السفلى إلى خط Sn–Pog'"), 'mm', 2.2, 1.6, B('Retrusive lower lip', 'تراجع الشفة السفلى'), B('Protrusive lower lip', 'بروز الشفة السفلى')],
  'N-Me': [B('Anterior face height (N-Me)', 'ارتفاع الوجه الأمامي (N-Me)'), 'mm', null, null, B('', ''), B('', '')],
};

export function table(m, lang = 'en') {
  const within = lang === 'ar' ? 'ضمن المعدل الطبيعي' : 'Within norm', mmU = lang === 'ar' ? 'ملم' : 'mm';
  return Object.entries(NORMS).map(([k, [label, unit, mu, tol, lo, hi]]) => {
    const v = m[k]; let status = '', flag = 'ok';
    if (mu !== null) { if (Math.abs(v - mu) <= tol) status = within; else { status = (v < mu ? lo : hi)[lang]; flag = Math.abs(v - mu) > 2 * tol ? 'high' : 'mild'; } }
    const u = unit === 'mm' ? mmU : unit;
    return { key: k, label: label[lang], unit: u, value: v, norm: mu === null ? '—' : `${mu} ± ${tol}${u === '°' ? '°' : u ? ' ' + u : ''}`, status, flag };
  });
}

export function skeletalClass(anb) { return anb > 4 ? 2 : anb < 0 ? 3 : 1; }
function severity(anb) {
  if (anb > 4) return anb > 8 ? 'severe' : anb > 6 ? 'moderate' : 'mild';
  if (anb < 0) return anb < -4 ? 'severe' : anb < -2 ? 'moderate' : 'mild';
  return null;
}
function verticalKey(fma) { return fma > 30 ? 'high' : fma < 20 ? 'low' : 'normal'; }

const WORDS = {
  en: { cls: c => `Class ${['', 'I', 'II', 'III'][c]}`, sev: { mild: 'mild', moderate: 'moderate', severe: 'severe' },
    vert: { high: 'Hyperdivergent (high angle)', low: 'Hypodivergent (low angle)', normal: 'Normodivergent' }, mm: 'mm', months: 'months' },
  ar: { cls: c => `الصنف ${['', 'الأول', 'الثاني', 'الثالث'][c]}`, sev: { mild: 'خفيف', moderate: 'متوسط', severe: 'شديد' },
    vert: { high: 'نمط عمودي متباعد (زاوية مرتفعة)', low: 'نمط عمودي متقارب (زاوية منخفضة)', normal: 'نمط عمودي طبيعي' }, mm: 'ملم', months: 'شهرًا' },
};

/** growth: 'growing' | 'adult' | 'unknown'; lang: 'en' | 'ar' */
export function diagnose(m, growth = 'unknown', lang = 'en') {
  const ar = lang === 'ar', T = (en, a) => (ar ? a : en), W = WORDS[lang];
  const c = skeletalClass(m.ANB), sevKey = severity(m.ANB), vKey = verticalKey(m.FMA);
  const sev = sevKey ? W.sev[sevKey] : null, cls = W.cls(c), vert = W.vert[vKey];
  const problems = [], goals = [], options = [], notes = [];
  const f = (v, d = 1) => v.toFixed(d), mm = W.mm;
  const dur = (a, b, extra = '') => ar ? `${a}–${b} ${W.months}${extra ? ' ' + extra : ''}` : `${a}–${b} months${extra ? ' ' + extra : ''}`;
  const opt = (title, text, time) => options.push({ title, text, time });

  if (c === 2) {
    const cause = m.SNB < 78 && m.SNA > 84 ? T('maxillary protrusion and mandibular retrusion', 'بروز الفك العلوي وتراجع الفك السفلي')
      : m.SNB < 78 ? T('mandibular retrusion', 'تراجع الفك السفلي') : m.SNA > 84 ? T('maxillary protrusion', 'بروز الفك العلوي') : T('the relationship between the jaws', 'العلاقة بين الفكين');
    problems.push(T(`Skeletal Class II, ${sev} (ANB ${f(m.ANB)}°), mainly due to ${cause}.`, `صنف ثانٍ هيكلي ${sev} (ANB ${f(m.ANB)}°)، ويعود أساسًا إلى ${cause}.`));
    goals.push(T('Reduce the Class II discrepancy and achieve Class I canine and molar relationships.', 'تقليل التباين من الصنف الثاني والوصول إلى علاقة صنف أول في الأنياب والأرحاء.'));
    if (growth === 'growing') {
      opt(T('Growth modification (phase 1)', 'تعديل النمو (المرحلة الأولى)'), m.SNB < 78
        ? T('Functional appliance to encourage mandibular advancement (Twin Block or Herbst), ideally around the pubertal growth spurt (check CVM stage).', 'جهاز وظيفي لتحفيز تقدم الفك السفلي (Twin Block أو Herbst)، ويُفضّل خلال طفرة النمو في البلوغ (تحقق من مرحلة نضج الفقرات العنقية CVM).')
        : T('Headgear (cervical or high-pull, chosen by vertical pattern) to restrain maxillary growth.', 'جهاز رأسي خارجي (عنقي أو عالي السحب حسب النمط العمودي) لكبح نمو الفك العلوي.'), dur(9, 15));
      opt(T('Comprehensive fixed appliances / aligners (phase 2)', 'تقويم ثابت شامل / مصففات شفافة (المرحلة الثانية)'), T('Detail the occlusion after growth modification.', 'ضبط تفاصيل الإطباق بعد تعديل النمو.'), dur(12, 24));
    } else {
      if (sevKey !== 'severe') opt(T('Orthodontic camouflage', 'التمويه التقويمي'), T('Fixed appliances or aligners with Class II mechanics: upper premolar extractions, or molar distalisation with TADs, and/or Class II elastics. Check the effect on lip profile first.', 'تقويم ثابت أو مصففات مع ميكانيكيات الصنف الثاني: خلع الضواحك العلوية، أو إرجاع الأرحاء بالمسامير التقويمية (TADs)، و/أو أربطة الصنف الثاني المطاطية. قيّم أثر ذلك على بروفايل الشفاه أولًا.'), dur(18, 30));
      opt(sevKey === 'severe' ? T('Orthognathic surgery (recommended to evaluate)', 'جراحة الفكين (يُنصح بتقييمها)') : T('Orthognathic surgery (if facial aesthetics are a priority)', 'جراحة الفكين (إذا كانت جماليات الوجه أولوية)'),
        T('Pre-surgical orthodontics to decompensate, then mandibular advancement (BSSO) ± genioplasty, or maxillary surgery as indicated. Refer to a maxillofacial surgeon.', 'تقويم قبل الجراحة لإزالة التعويض السني، ثم تقديم الفك السفلي (BSSO) مع أو بدون تجميل الذقن، أو جراحة الفك العلوي حسب الحاجة. التحويل إلى جرّاح الوجه والفكين.'), dur(18, 30, T('total', 'إجمالًا')));
      if (growth === 'unknown') notes.push(T('Growth status is unknown. If the patient is still growing, growth modification (functional appliance or headgear) becomes the first option. Check CVM stage or hand-wrist maturity.', 'حالة النمو غير معروفة. إذا كان المريض ما زال في طور النمو فإن تعديل النمو (جهاز وظيفي أو جهاز رأسي) يصبح الخيار الأول. تحقق من مرحلة CVM أو نضج عظام اليد.'));
    }
  } else if (c === 3) {
    problems.push(T(`Skeletal Class III, ${sev} (ANB ${f(m.ANB)}°)${m.SNA < 80 ? ', with maxillary retrusion' : ''}${m.SNB > 82 ? ', with mandibular prognathism' : ''}.`,
      `صنف ثالث هيكلي ${sev} (ANB ${f(m.ANB)}°)${m.SNA < 80 ? '، مع تراجع الفك العلوي' : ''}${m.SNB > 82 ? '، مع بروز الفك السفلي' : ''}.`));
    goals.push(T('Correct the anterior crossbite / reverse overjet and improve the jaw relationship.', 'تصحيح العضة المعكوسة الأمامية وتحسين العلاقة بين الفكين.'));
    if (growth === 'growing') {
      opt(T('Early maxillary protraction', 'السحب الأمامي المبكر للفك العلوي'), T('Face mask ± rapid maxillary expansion, most effective before about age 10; or bone-anchored maxillary protraction (miniplates + Class III elastics) in older children.', 'قناع الوجه مع أو بدون توسيع سريع للفك العلوي، والأكثر فاعلية قبل عمر 10 سنوات تقريبًا؛ أو السحب المثبت على العظم (صفائح صغيرة + أربطة الصنف الثالث) للأطفال الأكبر سنًا.'), dur(9, 12));
      opt(T('Monitor growth', 'متابعة النمو'), T('Mandibular growth can continue into the late teens; a definitive plan (camouflage vs surgery) may need to wait until growth finishes.', 'قد يستمر نمو الفك السفلي حتى أواخر المراهقة؛ وقد تحتاج الخطة النهائية (تمويه أم جراحة) إلى الانتظار حتى انتهاء النمو.'), T('Until growth ends', 'حتى انتهاء النمو'));
    } else {
      if (sevKey !== 'severe') opt(T('Orthodontic camouflage', 'التمويه التقويمي'), T('Fixed appliances or aligners with Class III elastics, lower incisor retraction (lower premolar extractions or distalisation with TADs). Limited by lower incisor inclination and periodontal support.', 'تقويم ثابت أو مصففات مع أربطة الصنف الثالث وإرجاع القواطع السفلية (خلع الضواحك السفلية أو الإرجاع بالمسامير TADs). محدود بميلان القواطع السفلية ودعم اللثة.'), dur(18, 30));
      opt(sevKey === 'severe' ? T('Orthognathic surgery (recommended to evaluate)', 'جراحة الفكين (يُنصح بتقييمها)') : T('Orthognathic surgery (alternative)', 'جراحة الفكين (بديل)'),
        T('Pre-surgical decompensation, then maxillary advancement (Le Fort I) and/or mandibular setback. Refer to a maxillofacial surgeon.', 'إزالة التعويض قبل الجراحة، ثم تقديم الفك العلوي (Le Fort I) و/أو إرجاع الفك السفلي. التحويل إلى جرّاح الوجه والفكين.'), dur(18, 30, T('total', 'إجمالًا')));
      if (growth === 'unknown') notes.push(T('Growth status is unknown. In a growing patient, early maxillary protraction would be the first option.', 'حالة النمو غير معروفة. في المريض الذي ما زال ينمو يكون السحب الأمامي المبكر للفك العلوي هو الخيار الأول.'));
    }
  } else {
    problems.push(T(`Skeletal Class I jaw relationship (ANB ${f(m.ANB)}°).`, `علاقة فكية هيكلية من الصنف الأول (ANB ${f(m.ANB)}°).`));
    goals.push(T('Treat the dental problems (crowding, spacing, rotations, incisor position) within the existing skeletal pattern.', 'علاج المشكلات السنية (التزاحم، الفراغات، الدوران، وضع القواطع) ضمن النمط الهيكلي الحالي.'));
    const protrusive = m['Upper lip'] > 6 && m['Lower lip'] > 5;
    opt(protrusive ? T('Comprehensive treatment, extraction considered', 'علاج شامل مع النظر في الخلع') : T('Comprehensive treatment (fixed appliances or clear aligners)', 'علاج شامل (تقويم ثابت أو مصففات شفافة)'),
      protrusive ? T('The lips are protrusive. If there is also crowding or bimaxillary dental protrusion, four-premolar extractions to retract the incisors may improve the profile.', 'الشفاه بارزة. إذا وُجد أيضًا تزاحم أو بروز سني في الفكين، فقد يحسّن خلع أربعة ضواحك وإرجاع القواطع من البروفايل.')
        : T('Align and level the arches. Extraction vs non-extraction depends on crowding (measure on models or intraoral scan) and incisor position.', 'رصف الأقواس وتسويتها. قرار الخلع من عدمه يعتمد على مقدار التزاحم (يُقاس على النماذج أو المسح داخل الفم) ووضع القواطع.'), dur(12, 24));
  }
  if (vKey === 'high') {
    problems.push(T(`Hyperdivergent (high-angle) vertical pattern (FMA ${f(m.FMA)}°, SN-MP ${f(m['SN-MP'])}°).`, `نمط عمودي متباعد بزاوية مرتفعة (FMA ${f(m.FMA)}°، SN-MP ${f(m['SN-MP'])}°).`));
    goals.push(T('Control the vertical dimension (avoid bite opening).', 'التحكم في البعد العمودي (تجنّب فتح العضة).'));
    notes.push(T('High angle: use vertical control (high-pull headgear, TADs for molar intrusion, posterior bite blocks). Avoid extrusive mechanics and long-term Class II elastics.', 'زاوية مرتفعة: استخدم التحكم العمودي (جهاز رأسي عالي السحب، مسامير TADs لغرز الأرحاء، كتل عض خلفية). تجنّب الميكانيكيات البازغة واستخدام أربطة الصنف الثاني لفترات طويلة.'));
  } else if (vKey === 'low') {
    problems.push(T(`Hypodivergent (low-angle) vertical pattern (FMA ${f(m.FMA)}°).`, `نمط عمودي متقارب بزاوية منخفضة (FMA ${f(m.FMA)}°).`));
    notes.push(T('Low angle: deep-bite tendency and strong musculature. Favour non-extraction where possible; bite opening may need incisor intrusion and levelling of the curve of Spee.', 'زاوية منخفضة: ميل للعضة العميقة وعضلات قوية. يُفضّل عدم الخلع قدر الإمكان؛ وقد يتطلب فتح العضة غرز القواطع وتسوية منحنى سبي.'));
  }
  if (m.Overjet > 4) { problems.push(T(`Increased overjet (${f(m.Overjet)} ${mm}).`, `بروز أفقي زائد (${f(m.Overjet)} ${mm}).`)); notes.push(T('Increased overjet raises the risk of incisor trauma, especially in children: consider earlier treatment.', 'البروز الأفقي الزائد يرفع خطر إصابة القواطع، خاصة عند الأطفال: فكّر في العلاج المبكر.')); }
  if (m.Overjet < 0) problems.push(T(`Reverse overjet / anterior crossbite (${f(m.Overjet)} ${mm}).`, `بروز أفقي معكوس / عضة معكوسة أمامية (${f(m.Overjet)} ${mm}).`));
  if (m.Overbite < 0) { problems.push(T(`Anterior open bite (${f(m.Overbite)} ${mm}).`, `عضة مفتوحة أمامية (${f(m.Overbite)} ${mm}).`)); notes.push(T('Open bite: check for habits (tongue thrust, digit sucking, mouth breathing) and airway. Options include habit appliances, molar intrusion with TADs, or surgical posterior maxillary impaction in severe skeletal cases. Relapse risk is high; plan long-term retention.', 'العضة المفتوحة: تحقق من العادات (دفع اللسان، مص الإصبع، التنفس الفموي) ومجرى الهواء. تشمل الخيارات أجهزة كسر العادة، غرز الأرحاء بالمسامير TADs، أو الرفع الجراحي للجزء الخلفي من الفك العلوي في الحالات الهيكلية الشديدة. خطر الانتكاس مرتفع؛ خطط لتثبيت طويل الأمد.')); }
  if (m.Overbite > 4) { problems.push(T(`Deep overbite (${f(m.Overbite)} ${mm}).`, `عضة عميقة (${f(m.Overbite)} ${mm}).`)); notes.push(T('Deep bite: levelling with incisor intrusion (utility arch, intrusion arch, aligner attachments) or anterior bite turbos; check for palatal impingement.', 'العضة العميقة: التسوية بغرز القواطع (قوس المنفعة، قوس الغرز، ملحقات المصففات) أو رافعات العضة الأمامية؛ وتحقق من انضغاط الحنك.')); }
  if (m['Upper lip'] > 4.9 || m['Lower lip'] > 3.8) problems.push(T(`Protrusive lips relative to the Sn–Pog' line (upper ${f(m['Upper lip'])} ${mm}, lower ${f(m['Lower lip'])} ${mm}).`, `بروز الشفاه بالنسبة لخط Sn–Pog' (العليا ${f(m['Upper lip'])} ${mm}، السفلى ${f(m['Lower lip'])} ${mm}).`));
  else if (m['Upper lip'] < 2.1 && m['Lower lip'] < 0.6) problems.push(T('Retrusive lips: avoid incisor retraction (a non-extraction approach is usually preferred).', 'تراجع الشفاه: تجنّب إرجاع القواطع (يُفضّل عادة العلاج دون خلع).'));

  const retention = T('Retention: bonded lingual retainers and/or removable retainers (night-time), long term.', 'التثبيت: مثبتات لسانية ملصقة و/أو مثبتات متحركة (ليلًا) على المدى الطويل.')
    + (m.Overbite < 0 || c !== 1 ? T(' Higher relapse risk for this pattern: plan longer retention and follow-up.', ' خطر الانتكاس أعلى في هذا النمط: خطط لتثبيت ومتابعة أطول.') : '');
  const records = T('Before finalising the plan: clinical exam, extra- and intraoral photos, study models or intraoral scan (crowding and Bolton analysis), panoramic X-ray (missing, impacted or unerupted teeth, root health), TMJ and periodontal assessment.',
    'قبل اعتماد الخطة: الفحص السريري، صور خارج وداخل الفم، نماذج دراسية أو مسح داخل الفم (تحليل التزاحم وبولتون)، أشعة بانورامية (الأسنان المفقودة أو المطمورة أو غير البازغة وصحة الجذور)، وتقييم المفصل الصدغي الفكي واللثة.');
  return { classNum: c, skeletalClass: cls, severity: sev, vertical: vert, problems, goals, options, notes, retention, records, duration: options.length ? options[0].time : '' };
}
