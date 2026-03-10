# Artifacts

 -  Git repository (you are in it)
 -  Best CNN model (see top.h5)
 -  Data repository (on class hard drive under ./speedracer/)
 -  Log of experiments (in this README)
 -  Information on team contributions (in this README)
 -  In-Class presentation (done in class -- #3)

## Experiment Log

We did a great many experiments. Here they are split up by type.

### a) data preprocessing (not in order)

Our initial approach was to scale the image down and convert it to greyscale. This, we speculated, would conserve enough information to drive effectively, but lower the dimensionality enought that the model could still clone our behaviour. This was not the case. The model simply spun around in place confused. We speculate the data was still too complex for the model to learn.

We tried removing the first and last 3s of every data collection session in pre-processing. We thought these times were the most likely to include erroneous data (i.e. involuntary controller input or rover staying in place because session had not started yet). This ultimately gave us cleaner data, so we kept it.

We tried making pixels fully white which surpassed a certain greyscale brightness value. This value was adjustable in our data processor, which helped us pick one which would show the tape lines and as little else additional as possible. We thought this would help the model not be distracted by erroneous data. This led to better performing models, so we kept it.

We tried removing noise using a denoising algorithm. This was because we had noticed small specs all over the screen from glare. This ultimately helped, so we kept it.

With all this, some frames had no illumination because everything was masked or denoised out. We fine tuned the levels of masking and denoising iteratively to find ones that worked. This helped.

We tried randomly duplicating frames where the rover was recieving strong steering input. This was to address the challenge where the rover was learning to just go straight all the time because that was the most frequent steering value in its training set. This ultimately made the model turn too much and collossally overfit because sometimes duplicate frames would be split so one was in the training set and one in the validation set (this ruined the sanctity of the validation set). We took it out.

We tried using the full image, because the rover kept hitting things and we hoped this might help it learn obstacle avoidance or memorize areas to avoid or turn based on the surroundings. This made the data too complicated and the model too big, so performance declined sharply into random movements. We got rid of this.

We tried adding a mirrored copy of each frame so that it would learn to turn left and right, even though all our training data was clockwise. This helped a little, so we kept it, removed it later, but ultimately kept it. This addressed a previous challenge where the model would only steer in one direction.

We tried filtering out some frames where the rover was steering straight, because we were having challenges where the model would never turn because most of its data was going straight. This ultimately decreased our training data size and there was no measurable impact on performance. We got rid of this.

We were having challenges with the rover completely ignoring the line and driving randomly, so we tried duplicating every frame. We would calculate the average position of the white pixels and add an artificial steering value that steered it toward that position. These fake frames were added to the training data so as to augment the real ones. This had much better performance, and it actually started to steer towards the line. However, this tactic felt extremely janky, and we were concerned that it would not scale to future performance increases. We got rid of it and tried something different.

We also filtered out data where the rover was going backwards. All of these situations were likely accidental. We did not assess whether this improved performance (it was in there from the beginning), but it is very likely that the model would have been worse without it.

We also tried (on our initial dataset which had bad data) filtering out the ton 25% of bag files based of fastest average throttle. We were realizing our data might have issues with fast or jerky driving, and we hoped this might fix them. We figured the worst driving probably happened when the rover was moving the fastest, but this filtering did not have a noticeable impact.

### b) data collection

Our initial approach was to practice several different steering styles over the course of data collection and hope that they would all average out to a fairly stable driving model. However, this did not work. C/ Sakamoto ended up pulling the first academic all-nighter of his life trying to fix a very confused model that was outputting random values or spinning in circles. In the morning, we decided it was probably the data, which was extremely diverse, included several examples of driving off the track and recovering, and had far too much fast driving. 

We started from scratch and collected an entirely new dataset filled with slower driving. We focused on keeping the model exactly over the line the entire time, and staying inside of all the turns. We prioritized smoother steering so that all frames from similar vantage points would consistently have similar steering values (as opposed to half of them having sharp turn values and the rest having none at all). When we trained with this data (even without changing the model) our model finally started making any visibly intelligent driving. Clearly, the issue was our old data.

We also had MASSIVE challenges with the rover hardware. Our first rover had controller issues on the first day of class. We were quickly switched to one of the white rovers, whose motor eventually broke. We swapped to borrowing another group's rover, but they needed it for their project. We switched to a smaller rover, but this one developed a strong right drift (i.e. it steered right no matter what the controller or model were instructing it). Finally, we tested on one last rover, at which point the project was done. All told, this was five different rovers. Exact handling and steering are different on different rovers, and so our data was not always fit to the rover we were deploying a model to.

Also, we spent many hours migrating things between different rovers and getting things to work. We once spent an hour and a half trouble shooting a rover, googling various blinking lights, and looking at mission planner error codes only to find that something was misconfigured on our remote. Charging batteries was a problem, and we often had to wait in the classroom late at night for 30 minute increments with nothing to do because we needed to test a model and all the batteries were dead. All of these hardware aspects were immense challenges that consumed massive amounts of time and ultimately drew out the data collection phase as well as the testing phase. There is a very steep learning curve here because we had never dealt with these rovers before and did not have the techincal skills to fix issues with them without significant research.

All told, we ended up collecting about 40 minutes of data on the white rovers, which later had to be discarded because of the aforementioned issues. We collected approximately another 40 minutes on the small rovers, which went into our final model.

### c) model creation (mostly in order)

We initially used a fairly large model with hundreds of convolutions and four dense layers. This model ended up performing suspiciously well. It was performing perfectly on training and validation data immediately after the first epoch. This was clearly something bad, so we added sample input, output, and prediction displays. We discovered that the data generation was doing something strange and capping values out at -3 and 3. Because PWM values are always over 900, it meant the model just had to learn to guess (3,3) for everything. We fixed this by removing the cap.

Then we discovered the model was too large. It was taking a very long time to train and appeared to be overfitting very badly. We tried adding dropout, max-pooling, and batch normalization to address this overfitting, but none of this seemed to be working.

After a lot of tweaking and combinations of different anti-overfitting methods, we decreased our model size. This helped with the overfitting, the MAE and loss were very small, and we thought we were ready to try it out. 

We put it on the track, and immediately realized that our rover was simply moving around randomly. The root issue of this, we have since surmized, was terrible data, but we did not know this at the time. What followed was a long series of different approaches to fixing this random and incoherent model driving, but none of them worked. I will summarize them in brief below:
 -  We scaled down the throttle and steering by a constant after the model's predictions (we kept this, it was a useful control to have)
 -  We shrunk the model even more to only several layers and far smaller layer sizes.
 -  We expanded the model much bigger and gave it access to the full images.
 -  We put the model back to its original size
 -  We tried different loss functions that would more heavily penalize indiscriminately going straight or turning the whole time
 -  We at various times took out or added back max pooling, dropout, and batch normalization
 -  We realized that our pixel values were being normalized during training but were between 0 and 255 during driving. We fixed this and tried several of the above experiments again.
 -  We tried an LSTM structure where the model saw the last 3s of control inputs. We thought it would learn to correct based on where it was steering when it went off course. It just learned to start straight and keep going straight instead.
 -  We tried randomly giving it 50% of its last 3s of control inputs, but it had the same problem.
 -  We tried giving it the last 3s, 1.5s, 1s, and 0.5s of frames, hoping for a model that remembered where it last saw the line and went back there. Instead, we crashed a process on our training computer and had to Ctrl-C out of it. This was too much data and required too large a model.

All of these experiments happened concurrently with changes in data preprocessing, but none of them worked.

When we realized our data was the problem, we reverted back to a fairly simple CNN with three convolutional layers and four dense layers. This was the structure that we kept for the rest of the project, although we changed the size a couple times (what ended up working was a slightly smaller version of this same model).

At various points, we also alternated between normalizing steering and throttle values or not normalizing them. We found that normalization did seem to work best, but that it also introduced numerous points of failure. We spent hours debugging things only to realize that the issue was incorrect training normalization, incorrect driving denormalization, or some other normalization-related issue. We ultimately kept it, but it was added and removed several times during this project.

Some key takeaways from this whole process were that the metrics can lie to you (MAE was low, but it was not driving smart), that a simpler model is often best (less points of failure, and its all you need), and that good data is a pre-requisite to model building.

## Team Contributions

C/ Sakamoto and C/ Owen both contributed extremely similar amounts of time to the project. It is really difficult to separate what one team member did or the other because most of the work time was done together -- sometimes in front of the same computer. 

A lot of the model simplification and slower data collection were driven by C/ Owen, which was ultimately instrumental in creating a functioning solution. C/ Owen also collected most of the data for that second dataset, which is what we ultimately used.

Much of the initial model configuration and a lot of the model experimentation were led by C/ Sakamoto, which gave us a solid baseline once we fixed our data. He also did some significant work on the data pre-processor.

Ultimately, most of the project was done together. 

All told, the team contributed a calculated total of 60 man hours to this project. Aproximately half of these hours occured out of class, and aproximately 3/8 of these hours occured out of class and late at night. C/ Owen sacrificed sleep during a nasty cold for this and C/ Sakamoto pulled his first all nighter. Since they realized their first model did not drive as they expected it would, the team was in the classroom just about every night of the following one week period working on it. 

There can be no doubt that each team member pulled their weight.

## Documentation

This README was written entirely by hand, but the coding aspects of this project heavily used GenAI. Chat links are provided below, but because of the scope of this project and the diversity of the issues we faced, there can be no guarantee that this is a complete list. We will put forth an honest effort, though. 

Our use of GenAI, although sometimes for advice, was mostly to implement ideas that we already had. Much of the lower level implementation was done with the help of GenAI, while we focused more on the various experiments and different tactics to help the model perform. GenAI was also heavily used to answer questions about the numerous hardware troubles we had.

https://gemini.google.com/share/2f81f4776677
https://gemini.google.com/share/1b44b9feb399
https://gemini.google.com/share/81195df91931
https://gemini.google.com/share/c74868de19f7
https://gemini.google.com/share/bbc8a12864d0
https://gemini.google.com/share/8754e136f622
https://gemini.google.com/share/0550f670f4a2
https://gemini.google.com/share/6acb45c88798
https://gemini.google.com/share/ac266b033171
https://gemini.google.com/share/6375ebaed277
https://gemini.google.com/share/b20ed177094c
https://gemini.google.com/share/482df9b47ba8
https://gemini.google.com/share/2ab2419be376
https://gemini.google.com/share/d496fcb8f208
https://gemini.google.com/share/2360260b084d
https://gemini.google.com/share/4e6268af4622
https://gemini.google.com/share/e08a486673e9
https://gemini.google.com/share/f6edc9c5496b
https://gemini.google.com/share/e7385693f013
https://gemini.google.com/share/46dc88a611e5
https://gemini.google.com/share/70baf8379f8a
https://gemini.google.com/share/ab8d00d124cb
https://gemini.google.com/share/78fb2e3f5205
https://gemini.google.com/share/c5d351d4e829
https://gemini.google.com/share/de94f52199cd
https://gemini.google.com/share/92830ff01259
https://gemini.google.com/share/75fbebc03280
https://gemini.google.com/share/65c1bc16ab14
https://gemini.google.com/share/c0e1df58b62e
https://gemini.google.com/share/4b7194888b14
https://gemini.google.com/share/a21144970463
https://gemini.google.com/share/5ca4697eac53
