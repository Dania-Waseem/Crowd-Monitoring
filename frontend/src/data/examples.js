// Real full-resolution test images from ShanghaiTech A/B, UCF_CC_50, and Beijing-BRT.
export const EXAMPLES = [
  {
    id: 'sha_dense',
    label: 'ShanghaiTech A (Dense)',
    dataset: 'ShanghaiTech Part A — IMG_23',
    file: '/examples/sha_dense.jpg',
    trueCount: 429,
    note: 'Dense outdoor crowd with small distant heads',
  },
  {
    id: 'ucf_extreme',
    label: 'UCF_CC_50 (Unseen Extreme)',
    dataset: 'UCF_CC_50 — Image 2',
    file: '/examples/ucf_extreme.jpg',
    trueCount: 1940,
    note: 'Unseen domain with extreme density & self-occlusion',
  },
  {
    id: 'shb_street',
    label: 'ShanghaiTech B (Street)',
    dataset: 'ShanghaiTech Part B — IMG_25',
    file: '/examples/shb_street.jpg',
    trueCount: 216,
    note: 'Busy street surveillance scene',
  },
  {
    id: 'brt_bus',
    label: 'Beijing-BRT (Bus Station)',
    dataset: 'Beijing-BRT — Low-Light',
    file: '/examples/brt_bus.jpg',
    trueCount: 6,
    note: 'Sparse transit surveillance in low light',
  },
]
