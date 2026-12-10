# Week-7-Project-Quantitative-AI-Forecasting
Philip Berg

1.2: The 30 day shows that the peaks are about the same. The yearly hides it since it is more data.
1.3: The 65 days that are held back are holidays?
2.3: The training mean won because it had information for each day and only looking at the future.
3.2: My regression line scored a 14.58. The tommorow = today lost becuase it has more data to look at rather than just future information. The straight line only knows what it is looking towards and cannot look back. 
4.2: My Mae dropped to 6.59, which tells me that there really isn't much to improve with how close the number is to 6.

Forecast method             Test MAE
------------------------------------
Training mean                  28.59
Linear regression              14.58
Tomorrow = today               14.25
Same weekday last week          8.99
Trend + weekday                 6.59

Part 2:

2.2: it has no activation function because the report is already running by the time it gets to that line of code.
3.1: mine went from 6.59 to 6.48, I think it got lower because it got trained 4x the amount that it was.
3.2: After starving the test my nueral network went down to 6.47 from 6.48, on time alone it is just looking at everyday as a whole instead of breaking it off into seperate weeks.
4.1:
The neural network clearly outperformed the linear regression model in this experiment. Even after reducing the amount of training the neural network of some learning opportunities, it still achieved a Mean Absolute Error (MAE) of 6.47. In comparison, the linear regression model remained at an MAE of 14.58. This is a significant difference and suggests that the neural network was much more effective at identifying patterns within the data. The lower MAE indicates that the neural network's predictions were consistently closer to the actual values than those produced by the linear regression model. Based on these results, the neural network appears to handle the complexity of the dataset much better. While linear regression is often useful because of its simplicity and interpretability, it may not have been flexible enough to capture all the relationships present in the data. The neural network, on the other hand, was able to learn more complex patterns and therefore produced more accurate results.
4.2:
When comparing the models with and without the weekday feature, there was very little difference in the neural network's performance. The neural network with the weekday feature achieved an MAE of 6.48, while the version without the weekday feature achieved an MAE of 6.47. The linear regression model also did not show any meaningful improvement, remaining at an MAE of 14.58. Based on these findings, it appears that the weekday feature did not contribute much additional predictive value to either model.
The most noticeable improvement I observed came from increasing the amount of training conducted by the neural network. By increasing the learning process by approximately four times, the MAE dropped from 6.59 to 6.48. Although the numerical change may seem small, it represented the largest improvement among the adjustments I made. This suggests that the density and duration of training had a stronger effect on performance than adding the weekday feature. The neural network was able to continue refining its internal weights and improve its predictions as it saw the training data more frequently.
In a real-world project, this would likely influence the approach I take when trying to improve a model. Rather than immediately adding new features, I would first consider whether the model has been trained sufficiently. If additional training can reduce error and improve accuracy without requiring major changes to the dataset, it can often be a practical and efficient solution. Based on the results from this project, increasing the training density appeared to be one of the most effective methods for improving the neural network's MAE.
4.3:
One aspect of the results that surprised me was that the neural network outperformed the linear regression model in both parts of the assignment. I am not completely sure why the performance gap remained so large, especially in the second part. However, there are some differences between how the two models were trained that may help explain the outcome.
In Part 1, the neural network was trained using data that included information for every weekday and was organized by weeks. This structure may have given the neural network additional context and allowed it to learn patterns that changed from week to week. The linear regression model, in contrast, treated the data more generally and was not specifically trained to recognize differences across weeks. As a result, it may have missed relationships that the neural network was able to learn.
In Part 2, I expected the neural network's performance to become much closer to that of the linear regression model because the overall structure of the problem was more similar. I only made the modifications that were required, yet the neural network still produced a lower MAE. In fact, its error remained lower than the linear model and was even improved when I increased the amount of training. This suggests that the neural network continued to benefit from its ability to learn more complex relationships within the dataset, even when the overall model setup was closer to that of the linear regression approach. Overall, the results demonstrate the advantage of neural networks when dealing with data that may contain patterns that are not easily captured through simple linear relationships.

Forecast method             Test MAE
------------------------------------
Training mean                  28.59
Linear regression              14.58
Tomorrow = today               14.25
Same weekday last week          8.99
Neural network                  6.47