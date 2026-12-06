// Numbers from improved/results/evaluation_v2 (executed Comparative_Evaluation notebook) and baseline/README.md.
export const TEST_MAE = [
  { dataset: 'Beijing-BRT', baseline: 2.33, tta: 2.33, improved: 2.10, change: -10.0, better: 45.7, sig: 'no (p = 0.80)' },
  { dataset: 'ShanghaiTech B', baseline: 30.33, tta: 30.33, improved: 16.75, change: -44.8, better: 84.2, sig: 'yes' },
  { dataset: 'ShanghaiTech A', baseline: 243.77, tta: 240.85, improved: 67.70, change: -72.2, better: 89.0, sig: 'yes' },
  { dataset: 'UCF_CC_50 (unseen)', baseline: 1092.83, tta: 1070.09, improved: 402.04, change: -63.2, better: 94.0, sig: 'yes' },
]

export const PCT_OF_MEAN = [
  { dataset: 'Beijing-BRT', baseline: 17.9, improved: 16.1 },
  { dataset: 'ShanghaiTech B', baseline: 24.4, improved: 13.5 },
  { dataset: 'ShanghaiTech A', baseline: 56.2, improved: 15.6 },
  { dataset: 'UCF_CC_50 (unseen)', baseline: 85.4, improved: 31.4 },
]

export const SUBSETS = [
  { dataset: 'ShanghaiTech A', subset: 'dense third', baseline: 518.87, improved: 123.67 },
  { dataset: 'ShanghaiTech A', subset: 'worst decile', baseline: 593.27, improved: 141.93 },
  { dataset: 'ShanghaiTech B', subset: 'dense third', baseline: 70.96, improved: 36.67 },
  { dataset: 'ShanghaiTech B', subset: 'worst decile', baseline: 134.58, improved: 56.60 },
  { dataset: 'UCF_CC_50', subset: 'dense third', baseline: 2164.72, improved: 713.78 },
  { dataset: 'UCF_CC_50', subset: 'worst decile', baseline: 1725.70, improved: 1057.28 },
  { dataset: 'Beijing-BRT', subset: 'dense third', baseline: 3.92, improved: 2.54 },
  { dataset: 'Beijing-BRT', subset: 'sparse third', baseline: 1.05, improved: 1.93 },
  { dataset: 'Beijing-BRT', subset: 'evening', baseline: 1.48, improved: 1.66 },
]

export const PRESERVATION = [
  { dataset: 'Mall', dedicated: 1.43, start: 7.16, improved: 5.81, change: -18.9 },
  { dataset: 'FDST', dedicated: 1.27, start: 2.87, improved: 3.05, change: 6.1 },
  { dataset: 'UCSD', dedicated: 0.76, start: 6.24, improved: 8.14, change: 30.5 },
  { dataset: 'Venice', dedicated: 8.35, start: 26.92, improved: 21.17, change: -21.4 },
]

export const WEAKNESSES = [
  { id: 'W1', name: 'Dense crowds / small heads', tier: 'primary', missed: '52% / 96%', fix: 'fine-tune on ShanghaiTech A/B, scale jitter towards enlarging' },
  { id: 'W2', name: 'Loss of detail (noise, blur, low-res, JPEG)', tier: 'primary', missed: '49% / 85%', fix: 'one view of every training pair is damaged' },
  { id: 'W3', name: 'Occlusion', tier: 'secondary', missed: '32% / 49%', fix: 'grey rectangles; hidden heads removed from labels' },
  { id: 'W4', name: 'Low illumination', tier: 'minor', missed: '17% / 41%', fix: 'darkening down to x0.15 in training' },
  { id: 'W5', name: 'Zoomed-out view', tier: 'minor', missed: '14% / 39%', fix: 'same as W1 (scale jitter)' },
]
