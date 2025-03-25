- **2021.03.06**: Comparison on Hand Dataset:

|                            | mAP50 | mAP50-95 | P     | R     | Time(ms) |
| -------------------------- | ----- | -------- | ----- | ----- | -------- |
| v6-ghostnet                |       |          |       |       |          |
| v6-resnet18spool+spp+panet |       |          |       |       |          |
| v6-resnet18+spp+bifpn      |       |          |       |       |          |
| v6-resnet18+bifpn          |       |          |       |       |          |
| v6-resnet18+panet          |       |          |       |       |          |
| v6-resnet18+fpn            |       |          |       |       |          |
| v6-resnet18spool+fpn       |       |          |       |       | 5        |
| v6-repvgg+fpn(A1)          |       |          |       |       | -        |
| v6s-mbv3                   |       |          |       |       | 3        |
| v5s                        | 58.2  | 91       | 0.678 | 0.917 | 10       |

- **2021.03.02**: Comparasion on coco

|                            | mAP50 | mAP50-95 | P    | R     | Time(ms) |
| -------------------------- | ----- | -------- | ---- | ----- | -------- |
| v6-ghostnet                |       |          |      |       |          |
| v6-resnet18spool+spp+panet |       |          |      |       |          |
| v6-resnet18+spp+bifpn      |       |          |      |       |          |
| v6-resnet18+bifpn          |       |          |      |       |          |
| v6-resnet18+panet          |       |          |      |       |          |
| v6-resnet18+fpn            |       |          |      |       |          |
| v6-resnet18spool+fpn       |       |          |      |       | 5        |
| v6-repvgg+fpn(A1)          | 32.7  | 52.4     | 0.35 | 0.617 | -        |
| v6s-mbv3                   |       |          |      |       | 3        |
| v5s                        |       |          |      |       | 10       |

- **2021.01.15**:

Currently leaderboard on same dataset:

|                            | mAP50    | mAP50-95 | P     | R     | Time(ms) |
| -------------------------- | -------- | -------- | ----- | ----- | -------- |
| v6-ghostnet                | 96.1     | 70.4     |       |       |          |
| v6-resnet18spool+spp+panet |          |          |       |       |          |
| v6-resnet18+spp+bifpn      |          |          |       |       |          |
| v6-resnet18+bifpn          |          |          |       |       |          |
| v6-resnet18+panet          |          |          |       |       |          |
| v6-resnet18+fpn            | 99.1     | 79.7     | 0.711 | 0.975 |          |
| v6-resnet18spool+fpn       | 98.4     | 77.6     | 0.773 | 0.987 | 5        |
| v6-repvgg+fpn(A1)          | **99.2** | **81.6** | 0.796 | 0.987 | 10       |
| v6s-mbv3                   | 93.7     | 64.1     |       |       | 3        |
| v5s                        | **98.5** | 78.2     |       |       | 10       |

  notes:
  * v6-repvgg-fpn potentilly become the best model, it increase mAP very quickly.

- **2020.10.01**:
  to test, mbv3-s with ASFF, see the model can work or not.

- **2020.09.27**:
  New experiment on GhostNet backend v6, see what's the final AP gots,
  this model should slightly larget than yolov6s-mbv3 (since mbv3 using a smaller version).
  Currently: (input 800)s
  mAP@75: 92.1 mAP@50: 59
  mAP@75: 92.8 mAP@50: 60.06
  mAP@75: 94.9 mAP@50: 65.9
  mAP@75: 95 mAP@50: 66.3
  mAP@75: 95.1 mAP@50: 66.8
  mAP@75: 95.2 mAP@50: 67.2
  mAP@75: 95.3 mAP@50: 67.7
  mAP@75: 95.9 mAP@50: 69.9
  mAP@75: 96 mAP@50: 70
  mAP@75: 96.1 mAP@50: 70.4
  Better than v6-mbv3! And almost to catach up v5s!

- **2020.09.23**:
  Fixed mobileenetv3 model issue,
  now smaller version mobilenetv3 3X faster than original, 5X faster on CPU time!
  Model size from 29M -> 2.2M!
  Best mAP of Mobilenetv3 now gets: mAP@50: 93.7 mAP@75: 64.1

- **2020.09.22**:
  We are experimenting on change backbone to mobilenetv3. Here is the result:

  mobilenetv3-large: mAP@50: 0.94, map@75: 0.64
  mobilenetv3-small: mAP@50: 0.92, map@75: 0.595

  Speed:
  v5s: 12ms, mbv3-large: 17ms, mbv3-s: 14ms
  why it still slower than v5s?? mbv3 model size only 7M while v5s has 29M
  now another mb3-s gots a 9ms speed replace first conv with Focus layer.

- **2020.09.15**:

  Add Spinenet as backbone (49S), but computation cost bigger than yolov5s, 5ms slower while accuracy maybe higher than yolov5s.

- **2020.09.02**:
  Fixed a bug in export_onnx.py, now it can export v3.0
  with Hardswish activatio model.

- **2020.08.21**:

  Upgrade to v3.0 yolov5, the model can achieve: mAP@50: 98.5 mAP@75: 78.8
  blub model v3.0 get a mAP@50 90 mAP@75 69.2 (with input size 900)

- **2020.08.14**:

  Start to prune model, 2 things going to do:

  1. Prune model;
  2. Add mask task upon yolo;

- **2020.08.10**:
  Using v2 model (PANet and CSP) can get a higher score on blub: mAP ~~0.807 0.468~~ , it's 0.809 0.484 now! it's 0.813, 0.494 now!

- **2020.08.05**:
  We are getting the mAP 0.704 0.428 for blub.

- **2020.08.04**:
  We are getting the 0.60 0.302 AP best for now.

- **2020.08.02**:

The best version model still be the v1, it can achieves mAP 98@50 78.4@75, while blub can not get such
mAP, maxium 80??

We are going to train best model on our blub dataset to see how much it can get.

1. Check if yolov5_s_v1 can get same result as yolov5_l, otherwise we are going to use distiller to do that.

- _2020.07.31_:

Conclusion:

1. CPS useless, more simple model more effective;
2. Mosiac is not useful, better tested turned it off or random enable it;

I found my model config have 2 mistakes:

1. Fault FPN connection to Detect layer;
2. Doesn't change connect layer num in FPN;

Fixed these mistakes and re-train.

- _2020.07.14_:

int8 quantization:

```
[07/14/2020-17:38:47] [I] Average on 10 runs - GPU latency: 7.24681 ms - Host latency: 8.29305 ms (end to end 14.4033 ms, enqueue 0.507001 ms)
[07/14/2020-17:38:47] [I] Average on 10 runs - GPU latency: 7.3587 ms - Host latency: 8.40858 ms (end to end 13.7786 ms, enqueue 0.529785 ms)
[07/14/2020-17:38:47] [I] Average on 10 runs - GPU latency: 7.2407 ms - Host latency: 8.28889 ms (end to end 13.6415 ms, enqueue 0.531488 ms)
[07/14/2020-17:38:47] [I] Average on 10 runs - GPU latency: 7.23 ms - Host latency: 8.28039 ms (end to end 14.3932 ms, enqueue 0.535172 ms)

```

_2020.07.06_:

Merged Prune support. this will enable reduce model size after prune, at least prune 30%?
Normal evaluation:

```
python3 test.py --weights weights/v5s_no_csp/best.pt --data me_exp/tl.yaml --img 800
```

_2020.06.31_:

Continue exp on ghostnet with 2 altinatives:

- extract layer from before the last one;
- try add SPP module to the last extracted backbone feature;

add SPP, now 6 epoch up to mAP 0.7.
try test extract from 2 and add SPP and do it.

turns out ghostnet backbone can not beat yolov5s, so.... sadly, give it up..
yolov5m can achieve 0.73 in only 2 epochs. and it doesn't have large object detect problem.

_2020.06.30_:

Exp on ghostnet backbone, the mAP got best 80.4, but the mainly issue is that:

- detection unstable, sometimes clear and close target will miss (this should not be happen);
- detected objects too small, lack of global context (a small box detected inside a target), we may want expand the receptive filed;

_2020.06.24_:
I am testing new model with PANet support.

```
Class      Images     Targets           P           R      mAP@.5  mAP@.5:.95: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████| 225/225 [00:24<00:00,  9.01it/s]
    all     1.8e+03     6.6e+03        0.53       0.854       0.803       0.588
```

seems not as good as previous one.

v1 version only using 3 epoch get 0.804 mAP:

```
  Images     Targets           P           R      mAP@.5  mAP@.5:.95: 100%|2/299██████████████████████████████████████████████████████████████████████████████████████████████████████████| 225/225 [00:27<00:00,  8.24it/s]
                 all     1.8e+03     6.6e+03       0.533       0.822       0.804       0.506
```
