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

Image 1. Narrative Clip Cameras used to register the logs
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

Image 2. Lifelogs data overview
# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/lifelogs_dataoverview.png)  

### 1. Enrich data set with image content information
 
With the aim to incorporate images content to enrich our data set and to be able to relacionate them with the activities taged we decided to processed the different .jpg files using modern detector algorithms based on neuronal networks. 

In our case, we decided to use [YOLO 9000](https://pjreddie.com/darknet/yolo/) (an improved version of previos YOLO libraries) that consist in a pretrained network able to distinguish 9000 diferent objects. 

In different to other similar approches, YOLO algorithms consist to apply a single neural network to the full image that devides the image into regions and predict bounding boxes and probabilities for each region. Finally, these bounding boxes are weighted by the predicted probabilities that can be filtered by a threshold value. 

Image 3. YOLO image processing
![YOLO schema](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/yolo9000.png)

### 2. Computing cost

Despite YOLO has a very good time performace compared with similar detectors, as every neuronal network based algorith has a not despreciable computational cost. During processing we try diferent aproches to minize this computational cost in terms of time because we have more than 88000 images!

* 4 CPU Linux Computer (1 single process): about 20s per image.
* 4 CPU Linux Computer (4 parallelized processes): about 6.5s per image.
* 1 GPU Windows Computer: about 0.13s per image.

Even in the best case thats about 4-5 days to complete the process.

Image 3. The lifelogs and images processing
# ![](https://raw.githubusercontent.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/master/data/wiki/image_processing_costs.png)
 
**# 3. Data analysis**

The main intention of the project was to understand the everyday life of lifeloggers. The exploration of a such widely interpreted subjected needed to have a structurized investigation framework. The second factor that might have an impact on the research capabilities was the available data of lifeloggers casual behaviour. Regarding it, the following problematic questions have been defined:

1.Are the lifeloggers connected?
2.How does look like the normal day in the lives of lifeloggers?
3.Does the lifelogger´s lifestyle have an impact on their life quality, taking as an example - the quality of health?

The first problem required the exploration of location data and the application of descriptive approaches from the fields of spatial analysis. At this part, the research aimed at finding common locations of the users that would give an insight where the loggers live or where they spend their free time. 
The second questions takes up a challenge of data reduction considering a timeline of various and meshed activities undertaken by lifeloggers throughout the experiment. This objective relied on analysing the activity´s sequences, the time when an action has started and has ended, and their daily repetitions.
Moving from exploration field and reaching up to more generic question, the problem of human lifestyle increasingly gains on importance. Everyday, the commercials offer several products to help people to lead a healthy lifestyle. Therefore, the question that appeared is: _“looking only at objects on images, is it possible to get insight into a quality of people's lives?”_

**3.1. Are lifeloggers connected?**

The objective of the location analysis was to identify if the seemingly separate loggers could be whenever and wherever connected. Did their everyday life-paths might have crossed anywhere around the space.
The lifelogger's dataset contained a text information of more than 100 unique locations visited by users and logged with an image. The location´s information has been assigned to 56.2% of images (N=49391). The location variable includes only names of visited places like home, work, bus no.40 or a place in Shanghai, etc. However, to positionate the places and to present them on the map was need to recode that text values into coordinates. To achieve this purpose, has been used geocoder library. It allowed to search for location through its name in order to return the full address or its parts: a city, a country and coordinates. Regarding data representation and its visualization, the lifeloggers locations have been presented at the city's level in global perspective and - in the details - at Ireland as the most popular locations visited by lifeloggers.

Mostly the users were logged in Dublin (around 80-90% of all locations). Then, we could assumed that it is their hometown or living place. The interesting fact was that the loggers turned out to be travelers. They were identified in the various places around the world. For instance, User 1 has been traveling to UK where he visited London and Manchester. User 2 took much more longer trip and traveled to China (Beijing). The User 3 was exploring Finland and - at most - its capital city - Helsinki.

Image 5. The top locations visited by life loggers
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/Top_location.png)

Regarding the frequencies of location's logs, we assumed that deeper exploration of motherland would be an interesting approach to get an overview of the user's daily life. In this analysis, we related multiple locations across Ireland with activities that the users took.
We claimed that the each location could be aligned to various categories of activities, that would throw some light on unknown places in Ireland.

Image 6. The visited locations in Ireland
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/Locations_versus_activities.png)

The most popular location was Dublin. Mainly, User 1 and User 2 were working there, however User 3 mostly was using a mobile or just resting.Looking on the map, two locations brought our attention - Sword and Malahide. At these places, logger 1 was only walking or had a dinner with someone.  Probably, such simple activities would not arouse a curiosity of anyone if not the their placement near the seaside. Sword is the county town with middle age castle and at Malahide the logger can find many restaurants. Together that places can be an interesting escapades option within the suburbs of Dublin.   
The conducted location analysis exposed that three loggers spend the largest amount of its time at the same city - in Dublin. Therefore, the users might have been connected and even, they could know each other, e.g. User 2 and User three visited relatively often Rathfarnham. The second conclusion regards the city´s characteristic. Apparently, it seems that information about human activities at certain location, can give an insight into unknown place and provide knowledge on it. 	 		

2.2. How does look like a day in everyday life of lifeloggers?
The everyday life comprises the ways in which people typically act and what they do habitually on a daily basis. Each day people go to work, eat, sleep, if they are studying, they go to school, when they have a free time - they read, watch TV or mee with friends. Therefore, by using the activities logs, we wanted to identify the similarities between various days and find  the pattern of an normal day at a regular week of a life of a lifelogger. 
The realization of this objective found its difficulty of unstructured data. The achievement of this goal required to:
Extract date and time of an activity from assigned image ID
Identify the sequences of activities and when an action is continued and when is interrupted by other activity (e.g. cooking and in the meantime - watching TV)
Identify what time an activity starts and when it is finished
Identify how long take a performance of a continued activity 

The dataset contained twenty activities: attending a seminar, biking, cleaning, cooking, driving, having drinks with somebody, having drinks\meal alone, having meal with somebody, meeting, mobile, plane, reading, resting, socializing, shopping, talking, transport, tv, walking, working. The activities´ sequence has been defined for each user and within days. In the next step, the daily schedule has been defined hourly. The action that was considered as a routine activity was an activity that appeared more than 4 times. The amount of “an action” was defined as its duration in minutes. In the daily schedule were presented the activities by an amount of a time that mostly a lifelogger is doing it (time in minutes as an median of all days within hours ranges). 

The results have been presented on interactive charts. To represent activities´ sequences, it was used circle chart (called also chord chart) of Lighting library. The normal day in the life of lifelogger was shown on a bubble chart designed with using Plotly library. The daily life analysis has been done for each of the user, what allows to compare them and find similarities between loggers.

Image 7. The daily schedule of lifelogger life and the sequences of activities - User 1
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/Daily_schedule_user1.png)
[Daily Schedule User 1](https://plot.ly/~aneta.marcinkowska/114/activities-by-users-in-percentage/), 
[Circle Chart User 1](http://public.lightning-viz.org/visualizations/8999361b-245f-433b-9f86-74a8ecd41413/public/)


Image 8. The daily schedule of lifelogger life and the sequences of activities - User 1
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/Daily_schedule_user2.png)
[Daily Schedule User 2](https://plot.ly/~aneta.marcinkowska/116/activities-by-users-in-percentage/
), 
[Circle Chart User 2](http://public.lightning-viz.org/visualizations/215fef34-a2b0-4f4f-aaba-d67d8e7dfcf5/public/
)


Image 9. The daily schedule of lifelogger life and the sequences of activities - User 1
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/Daily_schedule_user3.png)
[Daily Schedule User 3](https://plot.ly/~aneta.marcinkowska/118/activities-by-users-in-percentage/
), 
[Circle Chart User 3](http://public.lightning-viz.org/visualizations/a5ad452a-a474-4fc3-a9c8-8347dacc2691/public/
)


**2.3. How does look like a lifelogger´s lifestyle and does influence the life quality?**

Nowadays, the mass media promotes a fashion on a healthy lifestyle. At grocery store is many products labeled as ecological. Each day, a new type of diet is invented by the experts (gluten-free, vegan diet, without lactose, etc.). A sport gained in importance more than ever. The problem that we wanted to solve was to find the best way to measure the quality of a life and relate it with various lifestyles (if they are) performed by the users. 
Hence, the dataset contained several information on lifeloggers demographics and its physical aspects: age, gender, weight and height. That data combinations fitted perfectly into BMI calculation. However, what is BMI and how it is related to life quality.

According to World Health Organization, BMI is an acronym of Body Mass Index - is a simple index of weight-for-height that is commonly used to classify underweight, overweight and obesity in adults. It is defined as the weight in kilograms divided by the square of the height in metres (kg/m2). For example, an adult who weighs 70kg and whose height is 1.75m will have a BMI of 22.9.

**BMI= Weight/Height/Height*10000**

The BMI interpretation and weight classification is interpreted with below ranges:
* Underweight: less than 18.50
* Normal: 18.50-24.99
* Overweight: 25.00-30
* Obese: more than 30.0

By calculating BMI for the loggers, we found that User 1 and User 2 are in normal range however User 3 - is overweight. The, the objective of this study was to find which components of the lifelogger´s lifestyle can have an impact on it, and - does it possible to identify that by using logged images?

At the next step, we aggregated activities and the tags/objected recognized by YOLO into four dimensions with dichotomic categories:
* Food: junk food (pizza, hot dogs, cake, donuts, etc.) versus healthy food (broccoli, carrot, banana, apple, etc.),
* Active lifestyle: sport (baseball, skis, etc.) versus sedentary lifestyle (tv, book, laptop, etc.),
* Alcohol consumption: beverage without alcohol (cup, mug, etc.) versus alcohol (a glass of wine),
* Social life: workaholic versus active social life.

Taking as an example the habits of User 3 (high BMI), the consumption of junk food or the alcohol, and sedentary lifestyle may lead to obesity and have significant impact on human life quality.  

Image 10. BMI and lifelogger´s lifestyle
# ![](https://github.com/llevaNEUS/Lifelog-Project-Data-Science-UB-2016-2017-/blob/master/data/wiki/BMI.png)

2.4. The everyday life in terms of the mobility

Image 11. Heatmap of traveling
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

The research results allows to identify following conclusions:

- By using only images, it is possible to design a model which allows to predict human activities with the accuracy close to 80%. 

- Unfortunately, the algorithm works well when is personalized and applied to the same person. To extrapolate the algorithm from one user to another is not recommended. 

- YOLO is a state of the art solution. However, Deep Learning tools and algorithms find many barriers to get round and be used widely.

- The data processing and data cleaning is 70% of the success in achieving a good prediction results. 

- The futuristic vision of lifelogs become reality thanks to the innovative technologies
(e.g. smartwatches,   smart wristbands).

- The lifelogs can find many useful applications, for example: to increase health of the society, to build personal security tools, to  improve human knowledge about themselves.