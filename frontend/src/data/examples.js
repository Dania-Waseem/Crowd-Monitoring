// Bundled test examples so the live demo works in one click without searching for a photo.
// shb_street.jpg (IMG_106, GT=165) and brt_bus.jpg are clean test frames.
// For live CNN inference on SHA / UCF, replace sha_dense.jpg & ucf_extreme.jpg in public/examples/
// with the raw unannotated test JPEGs from SR_Part2/converted/ so GT dots are not in the input pixels.
export const EXAMPLES = [
  {
    id: 'shb_street',
    label: 'ShanghaiTech B (Street)',
    dataset: 'ShanghaiTech Part B — IMG_106',
    file: '/examples/shb_street.jpg',
    trueCount: 165,
    note: 'Clean street surveillance test image (165 people)',
  },
  {
    id: 'brt_bus',
    label: 'Beijing-BRT (Bus Station)',
    dataset: 'Beijing-BRT — Low-Light',
    file: '/examples/brt_bus.jpg',
    trueCount: 6,
    note: 'Clean sparse bus-station surveillance frame in real low light',
  },
  {
    id: 'sha_dense',
    label: 'ShanghaiTech A (Dense)',
    dataset: 'ShanghaiTech Part A — IMG_86',
    file: '/examples/sha_dense.jpg',
    trueCount: 579,
    note: 'Dense outdoor crowd with small heads (W1)',
  },
  {
    id: 'ucf_extreme',
    label: 'UCF_CC_50 (Unseen Extreme)',
    dataset: 'UCF_CC_50 — Image 31',
    file: '/examples/ucf_extreme.jpg',
    trueCount: 1998,
    note: 'Unseen domain with extreme density & self-occlusion',
  },
]
