# flood-holdout

![Radar image, water found by the network and water drawn by hand, Pakistan](pictures/cover.webp)

Can a flood map model be trusted in a country it has never seen?

Flood models are often tested on images from the same floods they were trained on. A relief team needs the opposite: a map for the next flood, in a new place. This project trains on ten countries, tests on the eleventh, and repeats that for all eleven. The figure shows Pakistan, one of the two hardest.

![Radar image, hand label and two methods for Pakistan](results/pakistan.png)

## Result

IoU over all labelled water, always for a country that was left out of training (1 is perfect):

| Country | Images | Otsu cut | Fixed cut | U-Net |
|---|---|---|---|---|
| Mekong | 30 | 0.496 | 0.756 | **0.872** |
| Nigeria | 18 | 0.306 | 0.554 | **0.735** |
| Spain | 30 | 0.276 | 0.597 | **0.726** |
| Paraguay | 67 | 0.197 | 0.490 | **0.563** |
| India | 68 | 0.242 | 0.453 | **0.529** |
| USA | 69 | 0.107 | 0.391 | **0.503** |
| Ghana | 53 | 0.090 | 0.379 | **0.444** |
| Bolivia | 15 | 0.381 | **0.543** | 0.419 |
| Sri Lanka | 42 | 0.188 | **0.568** | 0.378 |
| Pakistan | 28 | 0.134 | 0.195 | **0.292** |
| Somalia | 26 | 0.104 | 0.140 | **0.288** |
| All pixels together | 446 | 0.208 | 0.481 | **0.569** |
| All pixels, flood water only | 446 | 0.152 | 0.359 | **0.476** |

What this shows:

- One average hides the real answer. The same network scores 0.87 in the Mekong delta and 0.29 in Pakistan and Somalia.
- The U-Net beats the fixed cut in nine of eleven countries. In Bolivia and Sri Lanka the fixed cut, which is a single number, is better. There the network is careful: most of what it calls water is water, but it misses more than half of it.
- A single number learned from other countries (0.481) is far better than the usual automatic cut per image (0.208), which has to split every image in two even when it is almost dry.
- In Pakistan the best method finds about half of the labelled water, and only 40% of what it marks is labelled as water. That is not good enough to act on without a person checking.

## How it works

- The input is one radar image with two channels (VV and VH). Radar sees through cloud, which is why it is used in floods. Calm water reflects the signal away and looks dark.
- **Otsu cut**: for each image, pick the brightness that best splits it into two groups, and call the dark one water. No training.
- **Fixed cut**: one brightness limit for all images, chosen on the other ten countries.
- **U-Net**: a small neural network trained from zero on the other ten countries. The number of training rounds is fixed in advance, so nothing is tuned on the country being tested.

The score is intersection over union (IoU): the area that both the method and the hand label call water, divided by the area that either one calls water. "Flood water only" leaves out pixels that are water all year (JRC Global Surface Water), so rivers and lakes do not help the score.

## Data

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) by Cloud to Street: 446 hand-labelled images of 512 by 512 pixels at 10 m, from floods in 11 countries. The radar images come from Sentinel-1, a European Space Agency satellite. This is not NASA data.

## Run it

```
pip install -r requirements.txt
pytest
python flood.py
```

It downloads the images and trains 11 networks, one per country. Use a GPU. `python flood.py --countries Pakistan` runs one country.

The full run took 1 hour 50 minutes on a Tesla T4. `python flood.py --draw Pakistan` draws the figure again from the saved network.

## Limits

- Some countries have few images (Bolivia 15, Nigeria 18), and each country is one flood event. The score of a single country can change a lot with other images.
- Each network was trained once. Small differences between countries or methods may be chance.
- The network sees only the radar image. Height maps and a dry image from before the flood would probably help, mostly in dry areas where smooth sand looks like water.
- The hand labels are not perfect, and parts of some images were not labelled (grey in the figure). Those parts are not scored.
- Radar at this wavelength sees little water under trees or between buildings, so floods in towns are likely to be missed by all three methods.
