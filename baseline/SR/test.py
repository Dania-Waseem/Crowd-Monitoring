from Utils import model_test as mt
from Model import vgg_19
import sys

if __name__ == '__main__':
    m = mt.Model_Test(vgg_19.vgg19(True, vgg_19.VGG_Baysian_Ma),
                      sys.argv[2])

    if sys.argv[1].lower().startswith('vscrowd'):
        batch_size = 1
    else:
        batch_size = 4

    if sys.argv[1].lower().startswith('venice'):
        with_roi = True
        is_gray = False
    elif sys.argv[1].lower().startswith('ucsd'):
        with_roi = True
        is_gray = True
    else:
        with_roi = False
        is_gray = False

    if sys.argv[1].lower().startswith('fdst'):
        img_size = (640,360)
    elif sys.argv[1].lower().startswith('ucsd'):
        img_size = (720,480)
    else:
        img_size = None

    print(m.general_evaluate(sys.argv[1], {'datahandler': 'h_img','with_roi':with_roi,'is_gray':is_gray,
                                           'batch_size':batch_size,'img_size':img_size}, use_num_worker=False))