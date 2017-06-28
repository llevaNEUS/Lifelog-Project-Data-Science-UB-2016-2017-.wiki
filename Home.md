# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/wikiheader.png)  
# Lifelog project
## Advancing the state-of-the-art research in lifelogging as an application of information retrieval
### Postgraduate in Data Science and Big Data (UB 2016-2017)

Project to study and predict human activities related to lifelog data, developed by:

- Albert Comellas
- Manuel Forcales
- Aleix Llenas
- Aneta Marcinkowska
- Núria Pujol

Supervised by Dr. Petia Radeva.

# 1. Introduction
Lifelogging represents a social phenomenon whereby individuals can record their own daily lives in varying amounts of detail and for a variety of purposes. Lifelogging began with the idea of some sort of wearable gadget that automatically records data from you: pictures, location, blood pressure, temperature, feelings, activities… It has evolved since the first prototype, back in the 90s, and now technology enables and boosts the process and can provide meaningful insights about all the data recorded. 
 
By using software and sensors to generate a permanent, private and unified multimedia record of the totality of an individual’s life experience, lots of information can be extracted and deep and useful outputs can be generated. For this process to work, tons of multimedia data about the lifelogger and the environment of the lifelogger are recorded, cleaned and processed through complex and non-trivial algorithms. 
 
In this work, we used the data from three lifeloggers under the framework of the NTCIR-12 conference (NII Testbeds and Community for information access Research). The data consisted of images and information related to the activity that the lifelogger was performing, location, day, time, etc. 

![Narrative Clip used in NTCIR-12 data set](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/narrative-clip-woman.jpg)
 
A lot of effort was done to extract meaningful data for each image, using the most advanced Deep Learning techniques, and for the post-processing steps. Visualization techniques gives insights to understand the lifestyle of each subject, and Machine Learning algorithms provides the tools to predict the activity performed and future behaviour. Finally, we analyse the different applications of such systems and the kind of benefits or drawbacks that can provide to our always changing society. 

# 2. Task overview and data preparation

Lifeloging with us a huge amount of information to study human habits and lifestyle. Following this line of study we have focused our effort on give a response to these qüestions:  

1. How to identify if the different dataloggers are similar in therms of habits and lifestyle?  
2. How to identify convergences and connections between lifeloggers?
3. What describe a typical day of our lifeloggers?  
4. Can lifelogs records help us to describe the habits of each user and make predictions of future actions/activities?
5. Can modern image descriptors and classifiers give us valuable information in our habit humans study? 

With the porpouse to try to solve this question we have used a data set available from [NTCIR-12 Conference Dataset](http://research.nii.ac.jp/ntcir/permission/ntcir-12/perm-en-Lifelog.html). The dataset contains information about 3 lifeloggers life recordings for a period of about one month each composed by:

* **Images:** large collection of wearable camera images (2 images/ minute aprox.).
* **Metadata:** XML files containing basically locations (e.g. Starbucks cafe, home, work) and physical activities (e.g: walking, transport, cycling) related to each image.

# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/dataset_resumen.png)  

### 1. Enrich data set with image content information
 
With the aim to incorporate images content to enrich our data set and to be able to relacionate them with the activities taged we decided to processed the different .jpg files using modern detector algorithms based on neuronal networks. 

In our case, we decided to use [YOLO 9000](https://pjreddie.com/darknet/yolo/) (an improved version of previos YOLO libraries) that consist in a pretrained network able to distinguish 9000 diferent objects. 

In different to other similar approches, YOLO algorithms consist to apply a single neural network to the full image that devides the image into regions and predict bounding boxes and probabilities for each region. Finally, these bounding boxes are weighted by the predicted probabilities that can be filtered by a threshold value. 

![YOLO schema](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/yolo9000.png)

### 2. Computing cost

Despite YOLO has a very good time performace compared with similar detectors, as every neuronal network based algorith has a not despreciable computational cost. During processing we try diferent aproches to minize this computational cost in terms of time because we have more than 88000 images!

* 4 CPU Linux Computer (1 single process): about 20s per image.
* 4 CPU Linux Computer (4 parallelized processes): about 6.5s per image.
* 1 GPU Windows Computer: about 0.13s per image.

Even in the best case thats about 4-5 days to complete the process.

# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/computational_cost.png)
 
# 3. Data analysis

# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/sequence_activities.png)

# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/junk_food.png)

# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/heatmap_travelling_user_weekly.png)

# 4. Prediction

Classification and prediction techniques are at the core of this project. Our aim is to predict which activity a user is performing and will perform in the future by analysing images. All the code developed for this section can be found in the folder '3. Trainings and predictions'. 

In our case, we have analysed hundreds of images using YOLO with the final goal to extract tags of things that appear in each image. YOLO doesn’t have a binary answer to our questions (‘Is there a cat in this image?’), and instead, it gives us probabilities: ‘what are the chances that a cat is within this image?’. Thus, at the end, we have an array, X, with as many rows as images we have, and as many columns as tags our YOLO has returned. Each element in the array is the probability that such tag is present in our image, from 0 to 1. Therefore, ‘Apple’ having a 0.3 chance is small evidence that an Apple is present in the image, while ‘Baseball glove’ 0.9 is a strong evidence that such element is within the image. 

Our dataset also includes the activity performed by the user in each image, the y vector, and we will use this information to train our classifier and assess the accuracy of the model. 

![Features matrix](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/1.jpg)

### 1. Raw and simple prediction

First, we will use only the tags provided by YOLO and some of the most well-known classifiers: K-NN, SVM, Decision Trees and Random Forest.

Merging all data for the three users and performing the training and test (70%-30%) prediction, these are the results that we achive:
 
![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/2.jpg)

We can see that for the same train and test data, Random Forest is the best algorithm and SVM the worst, in terms of score. The accuracy is not higher than 0.6 and in the next part we will try to improve this result by generating more features. 

For the Random Forest classifier, the figure below shows the confusion matrix: 

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/3.jpg)

### 2. Adding ‘Home’ and ‘Weekend’ columns

For each image we know the location where the user was place at that time, and we also know the day of the week. Believing that such information could be translated to a binary column about place (‘Is he at home or not?’) and believing that a user changes behaviour depending if it’s a weekday or weekend (‘Is today weekend or not?’), such columns were added to the X matrix for prediction. 

Results show a little improvement in accuracy:

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/4.jpg)
 
### 3. Adding 8-bins RGB for each image

We belive that images can give us more clues about each activity and new features can be generated. YOLO gives information about the things that are inside a picture, but we also think that by analysing the RGB channels of each image we can help the classifier to perform better. 

Intuitively, what we are trying to do is telling to the classifier how the place where he/she is looks like. By analysing the 8-bins RGB of each image, we are helping the classifier to ‘see’ how his house looks like, how his work place looks like or how his hometown looks like. 

Thus, each image was analysed (see folder ‘2.Clean data and add extra features’) and the 8-bins RGB data were added to the X matrix after previously normalizing the values between 0 and 1. 

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/5.jpg)

Now our classifier is able to predict the activity performed by the user with almost 0.8 accuracy. Big improvement!

The confusion matrix shows a more clear and diagonal profile than before:

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/6.jpg)
 
### 4. Adding the last activity performed

Our final try is to add the last activity performed to the features matrix. This is done using two classifiers: First, we predict the activity value of each image, and second, we aggregate for each image the value of the previous activity that the user was doing to the features matrix. Later we apply a second classifier that takes into account the new information added.

Results show an improvement to the global score as well as to the confusion matrix:
  
 ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/7.jpg)

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/8.jpg)


###  5. Using different subjects for Training and for Test

So far, we have used all the data (from all 3 users together) to train and test our classifier, but we wonder if we can train the classifier with a subset of users and check the output results with another user. In the later case, the train and test data is coming from different indivuals and we can see if we can trully predict an activity of somebody new.
As an example, we have selected User2 as a training data and check the performance using User1 as the testing data. In this case the performance of the prediction accuracy is low, around 30 %. As can be seen the normalize confusion matrix does not show a diagonal fingerprint as many activities are wrongly predicted.

![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/3.Trainings%20and%20predictions/images/fig11_mff.png)

### 6. Summary Prediction
We have seen that the prediction not only depends strongly on the model to be applied but also on the data to be used.
Preliminary analisis not using the probability values but binary data (0 if the tag does not appear in the image and 1 if the tag appears) have shown that we add a lot of uncertainty and the prediction becomes much worst. On the contrary, we have seen that using the color RGB analisis the prediction becomes better.
Finally although our final model accuracy is good, is also too generic and does not work well for different individuals, it is not personalized and is difficult to generalize for unseen data.


#  5. Conclusions

- By using only images, it is possible to design a model which allows to predict human activities with the accuracy close to 80%. 

- Unfortunately, the algorithm works well when is personalized and applied to the same person. To extrapolate the algorithm from one user to another is not recommended. 

- YOLO is a state of the art solution. However, Deep Learning tools and algorithms find many barriers to get round and be used widely.

- The data processing and data cleaning is 70% of the success in achieving a good prediction results. 

- The futuristic vision of lifelogs become reality thanks to the innovative technologies
(e.g. smartwatches,   smart wristbands).

- The lifelogs can find many useful applications, for example: to increase health of the society, to build personal security tools, to  improve human knowledge about themselves.

