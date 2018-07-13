Overview of the Classification Pipeline Process

This document details the process of training a classification model using the Classifier Pipeline v0.3 (July 2018).

# Definitions

| Name | Definition |
| -----| -----------|
| Region of Interest | A region of interest in a frame that may or may not contain an animal. |
| Frame	| A frame of video.  May be either a frame from the clip or a frame taken from a track. |
| Channel | Each frame generates 5 channels which are thermal, filtered, flow_h, flow_v, and mask. |
| Thermal Channel | The thermal channel representing per pixel temperature. |
| Filtered Channel | The filtered channel, which has been background subtracted |
| Mask Channel | The mask channel, indicating which pixels are of interest 
| Optical Flow Channel | The per pixel screen space velocities. |
| Segment | A 3-second segment of a track. | 
| Track	| A series of regions that track an object of interest through a frame. |
| Clip | A 10sec-10min long video clip of recorded thermal vision. |
| Visit	| A sequence of clips containing the same animal with only short gaps in time between them. |

# Specs and General Information
* Clips are recorded on a raspberry pi with a [lepton 3](https://www.digikey.co.nz/en/product-highlight/f/flir/lepton-3-high-resolution-lwir-camera-module?utm_adgroup=General&mkwid=sPAwXsD1i&pcrid=266939587610&pkw=&pmt=b&pdv=c%7d&productid=&slid=&gclid=Cj0KCQjw-JvaBRDGARIsAFjqkkr98VImVRkUyn3zKlaSD9PsaWXtr7duTr2bm62QeLzwO7bURNLnHM4aApoaEALw_wcB) with a resolution of 160x120 at 9 FPS.
* Thermal values are 14-bit integer, typically ranging from 2,500 to 3,500
* Optical flow is calculated with OpenCV's dualTVL1 algorithm
* Scripts have been tested with Python 3.6, and TensorFlow 1.8, but should work on Python 3.5+ and TensorFlow 1.5+.
* [optional] MPEG4 export requires [FFMPEG](https://www.ffmpeg.org/) to be installed
* [optional] Blosc compression requires pytables to be installed (see this [post](https://github.com/saulpw/visidata/issues/121))
* Training takes a few hours on a GTX1070 on a dataset of approximately 29,0000 segments.
* Models are trained with the Adam optimizer, with learning rate 1e-4, and for 30 epochs.
* The model used as a recurrent convolutional neural network, using a 5 layer convnet connected to LSTM units.
* Dataset currently contains 6 classes (bird, false-positive, hedgehog, possum, rat, stoat), with approximately 29,0000 segments. 

# The Pipeline Process

## 1. Download Clips

The `download.py` script downloads CPTV files from the API server, including their metadata, and stores in them in a clips folder for processing.

## 2. Extract Tracks
The extract.py script extracts tracks from the CPTV files that are likely to represent moving objects.  
The tracking uses the following assumptions:
- Animals are relatively small (i.e not 50% of the frame)
- Animals are hotter than the background. 
- Animals move within the frame.  

Clips have been pre-tagged with labels indicating which animals are in the clip.  If the clip has been tagged with more than one animal we ignore it.  If it has a single tag we assume any tracks found are of this animal.  Unfortunately, this means the process will sometimes bring up false-positives, which must be removed manually via the hints file.
The track extraction process is as follows:

### Clip Analysis
Check if the clip has a ‘static’ background, that is one which does not change much or a ‘moving’ background.  Static clips have an estimated background calculated from the 10th percentile pixel values over the clip.  Tracking is much more effective with static backgrounds.

### Clip Rejection
Sometimes poor-quality clips come through the system, they are filtered out here.  The following rejections can occur
Short clips: clips less than or equal to 9 frames (1 second) are rejected.  Most likely these are corrupted video files.
Min/mean temperature: if the mean or max temperature of the video is outside of normal bounds the clip is rejected
Temperate range: If the temperate range of the clip is too high the clips is rejected.  Normally this means the camera has just turned on and is self-adjusting.

First the clip and analysed and checked to see if it is ‘static’ (i.e. background remains mostly the same) or ‘moving’.
Next clips are checked rejected based on some criteria, such as having reasonable min/max thermal values.

### Get filtered channel
For static background clips, the filtered channel is calculated as follows

![f1]

![f2]

[f1]: http://chart.apis.google.com/chart?cht=tx&chl=C_s%20=%20relu(C_t%20-%20C_b)
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=C_f%20=%20relu(C_s%20-median(C_s))
[f3]: http://chart.apis.google.com/chart?cht=tx&chl=C_f%20=%20relu(C_t%20-median(C_t)-40)
[cs]: http://chart.apis.google.com/chart?cht=tx&chl=C_s
[cf]: http://chart.apis.google.com/chart?cht=tx&chl=C_f
[cb]: http://chart.apis.google.com/chart?cht=tx&chl=C_b
[relu]: http://chart.apis.google.com/chart?cht=tx&chl=f(x)=max(x,0)

Where ![cs] is the subtracted frame, ![cf] is the filtered frame, ![cb] is the estimated background and relu is the function 

![relu]

By applying the relu twice any DC changes in temperature can be adjusted for.  For example, if the scene gets hotter or colder over time these will be compensated for.

On clips that had a moving background detected the following formula is used instead.

![f3]

This algorithm is far less effective

### Mask
A mask is created by setting a threshold value. 
The threshold value is taken automatically as half of the 99th percentile temperature value then bounded between and 30, 50.  However, the minimum threshold level can be adjusted to be more or less sensitive.

A 5x5 Gaussian blur is applied to the thermal values, then values above the threshold are set to 1, and values below or equal are set to 0.

### Region of Interest Detection
Regions of interested are found by running connected components over the mask.  Regions are extended 6 pixels outside the bound box that would contain the mask pixels.

Regions with fewer than 8 pixels are ignored, as are regions whose pixel variance (the variance of the thermal pixels deltas between this frame and the previous) is below 2.0 units.

### Track Matching
Regions are matched to tracks as follows:

Regions are compared to existing tracks and given a score based on their distance from the tracks predicted location this frame, and the relative size distance.  Tracks are matched greedily to the regions so long as the distance/size differences are not too extreme.

Any remaining regions are considered as candidates for new tracks.  If the region does not overlap an existing track a new track for this region is created.

Tracks that could not be matched to a region are marked as ‘lost’ and terminated if they do not require a region within 9 frames (1 second).

### Filter Tracks
Tracks are assigned a score based on how much they move from their origin. How much the move in general, and the number of active pixels they contain.  Tracks are ordered by this score so that the first track is the most ‘interesting’ track.
Tracks that do not meet minimum duration, mass, or movement requirements are excluded, as to tracks that overlap other tracks too often.

Only the 10 best tracks will be considered for further processing.

### Generate Optical Flow
Optical flow is generated per pixel over the entire clip.  This process is quite slow so it is only performed if at least one good track was found.  The optical flow algorithm used is the DualTVl1 algorithm with the optimizations mentioned [here](https://stackoverflow.com/questions/19309567/speeding-up-optical-flow-createoptflow-dualtvl1).

### Apply Hints
The maximum number of tracks to export for a specific clip can be set via the hints file.  If this is set to zero the clip will not be processed at all.  If the tracking algorithm is generating false-positives, or other animals have been included, this can be used to only output the first, and best, track.

### Export Tracks
Tracks that were not filtered out are exported to an HDF5 track database.  For each frame in the track, the region of interest is extracted with all 5 channels and written to the database.

Although the processing above is done in 32bit float the channels are converted to the int16 format for better size and compression ratios.  This conversion is done as follows.  The raw thermal values are 14bit integers, so no precision is lost there, however, the optical flow is scaled by 256.0 in order to maintain subpixel precision.

### [optional] Generate MPEG previews
MPEG preview files can optionally be generated.  These can take some time to create but offer a lot of insight into the tracking process.  A per clip MP4 file will be created showing the thermal, filtered, mask, and flow channels, as well as the regions of interest in grey, and the tracks in various colours.

Separate, MPEG files can be generated for each track as well which the aspect distorted contents of each tracking frame over time.
 
## 3. Build Dataset
Once tracks have been extracted a dataset can be built via `build.py`.

The dataset provides the following functions:

### Breaks tracks into 3-second segments for training
Tracks can be of arbitrary length.  The build process breaks these tracks into overlapping 3-second segments, where a new segment is taken every 1 second.  I.e. a 4-second track would be broken into 2 segments, one containing seconds [0,1,2] and one containing seconds [1,2,3].

Segments with a low number of active pixels are removed, as it is unlikely that they contain enough information to train on.

### Splits data into three sets, train, validation, and test.
The data is split into the three sets required by `train.py`.  

The data in the database can be considered as follows:

- Segments: The number of segments for each class (roughly speaking the number of seconds of footage)
- Tracks: The number of tracks we found for each class
- Camera Days: The number of unique camera days we saw this class for.  For example, 1 camera over 5 days would count as 5, and 5 cameras over 5 days would count as 25.

For training the _diversity _of the dataset is important.  For example, a single 10-minute track of a possum in a trap would generate 600 segments but contains less useful information than 3 30-second tracks taken from different cameras, over different days.

Furthermore, in order for the test and validation sets to be good indicators of generality, they must not be too highly correlated to the training set.

#### Data splitting
Assigns class-camera-days into either the training, validation or test set.  That is, if an animal was seen on a given day, on a given camera, then data from that camera, on that day, cannot be used in either the validation or test sets for that class.

#### Minimum requirements
Make sure to assign a minimum number of segments, tracks, and camera-days to the validation and test sets.  The segments requirement makes sure three is enough data, whereas the track and camera-days requirement makes sure there is enough diversity of data.  For example, the test set cannot be made up of just footage from one camera on one day, even if that day generates enough segments.

#### Heavy camera days
‘Heavy’ camera-days are days which have much more segments than normal.  Assigning these to the test and validation sets wastes a lot of valuable data, so these are always assigned to the training set.

#### Maintaining constancy
Sometimes the dataset will need to be updated, and the results compared against previous results.  If the training and validation sets change each time this can make comparing results impossible.  Therefore a template file is used which is simply a previous dataset.  Validation and test splits will be adjusted to use, as much as possible, the same camera-days for each class, as was used in the template.  Sometimes additional camera-days will be added to meet new minimum requirements, or if another class has been added.

### Rebalance class labels via random sampling
Every segment in the dataset is assigned a weighting which is its retaliative likelihood of being selected.  By adjusting the weights the dataset can be balanced such that each class is sampled with equal likelihood even if the classes contain different numbers of segments.  Both the training and validation set use this method, whereas the test set uses subsampling at the segment level so that it can be evaluated in its entirety once built.

**Applies some filtering late in the process, such as which classes to include.**

Adding and removing classes can be done at the dataset level without having to rerun the (much slower) track extraction process.  This allows for changes late in the pipeline to be applied without having to rerun the track extracting.  Minimum mass requirements can also be set at this point. 

### Data Augmentation
The dataset provides the ability to augment the data.  This is turned on by default on the training set.  The following augmentations are used:

#### Starting frame jitter
The segments starting frame is jittered by +- 5 frames when loading.

#### Random cropping
Random crops are taken from the original tracking frame.  The frames in the dataset are recorded with 6 pixels of padding.  During augmentation, the left and right corners are inset independently by between 0 and 5 pixels inclusive causing random scaling, translation, and distortions.  If no augmentation is applied the corners are inset by 2 pixels by default.

#### Random flipping
The segment is flipped horizontally 50% of the time.

#### Random level adjustment
Thermal levels are randomly offset and scaled 75% of the time.
 
## 4. Training
The `train.py` script trains a model to classify each animal class based on the dataset provided.

The process is as follows:

### Loading the segment
The initial pre-processing is done by the dataset.  First, a batch of segments is randomly sampled from the dataset.  Then pre-processing is applied, which includes augmentation as outlined above.  The cropped frames will then be scaled to the desired size, which is currently 48x48.  The thermal channel will be referenced by the median thermal value of the original clip frame.  This means that the thermal values are ‘how much hotter are we than the general ambient temperature’.  

Because the processing time to load segments can be high the segments are loaded asynchronously with separate processes.  This allows the GPU t train while the segments are streamed in concurrently.  Loading segments typically takes 2-3 CPU cores to keep up with the GPU training.

All 5 channels are passed to the model, even though most of them are not needed.

### The Model

#### Pre-processing (model)
The model provides some more pre-processing as follows:

**Thermal:** A threshold is applied to a copy of the thermal so that values below the threshold are set to the threshold level.  This removes much of the background.  The values are then scaled to be roughly unit norm.  Not thresholding the thermal channel will often result in overfitting.

**Optical Flow:** The optical flow values are normalised to be roughly unit norm.

#### Thermal Stream
The thermal channel is then based on a convolutional tower that processes the thermal channel.
This is currently a 5 layer convolutional neural net partly based on <reference>.  

#### Optical Flow Stream
Optionally an optical flow stream can be used.  This process the optical flow in parallel.  Both optical flow channels are included, along with the thermal channel.

#### LSTM Units
The output of the thermal and flow streams are concatenated together and feed as inputs into LSTM units.  The LSTM units allow the model to process video and make connections over time with what was seen

#### Softmax Classifier
Finally, a SoftMax classification is performed on the output of the LSTM units.  Label smoothing <ref> is applied to encourage the model not to make such strong predictions reducing the likelihood of high confidence, but wrong, outputs.

### Model Variations
Two variations of the model are provided.

A low quality “LQ” version, which is designed to run on the Raspberry Pi.  This uses convolutional striding instead of max pool, and limits the number of filters and LSTM units.  

A higher quality “HQ” version is also provided which is designed to be run on a server, and offer the best possible classification accuracy.  This typically takes 3x as long to train but gains a 

| Model | Training Time (per segment) | test set error |
| ----| ---- | ----|
| LQ | 5ms | 6.0% |
| HQ | 17ms | 3.4% |

Each model can also optionally disable optical flow, which both reduces the model’s computation and allows the very costly optical flow generation step to be skipped.  Removing optically flow typically increases the error rate by about 4%-5%

## 5. Classification
Once a model has been trained it can be used for classification via the classify.py script.  It works by loading in a CPTV video file, extracting the tracks, and then classifying them.

The classification script will use a very similar tract extraction process to extract.py (they both share the same module “trackextractor.py”. However, there are some differences:

- Tolerances are turned up on the classification script, allowing more tracks to be generated.  This is because any false-positives generated can be filtered out by the classification process.
- Padding is set to 4 pixels instead of the default 6.  The reason 6 pixels is used during track extraction is to give the augmentation some extra room for cropping.  On average the augmentation will use 4-pixels so this is what is used during classification

Once tracks have been extracted from the clip they are feed to the classifier, frame by frame for identification.  Because the model is a recurrent neural network sequence of any length can be feed into the model, however, results may not be optimal with short sequences.

### Summarising per frame classification into a track classification

The per frame classifications are smoothed using an exponential moving average (EMA) in order to remove any transient spikes in the predictions and to discourage making strong predictions on short amounts of data.  The following heuristics are also applied.

Track frames with a small number of active pixels are penalised in terms of their score for all classes
False-positive scores are multiplied by 0.8 so that a strong false-positive identification is always beaten by a strong animal classification.

Track frames bumped up against the edge of the frame are also penalised.

## 6. Evaluation
One last step in producing a model is to run the model on some CPTV files not seen during training.  This will provide some insight into how well the model does on real data and will uncover any issues resulting from differences in the classification pre-processing as compared to the training.

The dataset also applies some filtering which will not be applied here, so the model will often perform worse on these clips.  

The MPEG output from the evaluation step can give guidance on how well the model is performing on specific examples.
