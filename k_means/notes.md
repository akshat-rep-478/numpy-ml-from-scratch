prediction: i think it just groups things based on there similarity 
correction: k means clusters things not just based on there similarity but also based on there distance from the cluster mean

Failure modes 
1. why was it invented 

2. what assumptions it quietly makes 

3. where does it fail silently 

4. what can replace it when it breaks? 

prediction on the working of code (break step) 
1. Will the labels agree 100%, or only roughly? Why? 
i think the labels wont agreee 100% but only roughly cuz scikit learn does it 10 times by default, i was wrong the labels would 
match near 100% as the starting point is same for both 
2. How many iterations will it take on three well-separated blobs: about 4, about 40, or about 400?
i think it should be donr in 4 - 10 iterations yup we got it

3. Change the seed for init a few times. 
Sometimes k-means lands on a worse answer with higher inertia. That's the main failure mode: it finds a local minimum, 
which is why scikit-learn runs it 10 times by default.
here Eight of the ten seeds reach inertia 592.3, but seeds 2 and 3 get stuck near 2341, about four times worse. 
Both of those runs converged and stopped without any error.
-The algorithm only finds a local minimum, and where it ends up depends on where it starts.
-Nothing in the output tells you a run was bad. The only signal is comparing inertia across runs.

4. Put two initial centroids close together or inside the same blob. Does it still find all three clusters?
i think it will find all 3 clusters, k-means can converge to a bad solution when a group of points starts with no 
centroid near it. Starting centroids being close together is not by itself the cause, since several close starts still 
recovered in my tests.

5. Run it with k = 2 on the three-blob data. Notice that it still gives an answer, and that nothing tells you the k was wrong.
k must be chosen by the user. With k=2 on three-blob data, k-means returns a confident-looking result (two clusters) 
that merges two real groups, and nothing in the output flags it.