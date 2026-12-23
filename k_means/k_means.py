import numpy as np
import os
os.makedirs("images", exist_ok=True)
# assign
def assign(X, centroids):
    # distance from every point to every centroid: shape (n_points, k)
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return np.argmin(dists, axis=1)

# update
def update(X, labels, centroids):
    new = centroids.copy()
    for j in range(len(centroids)):
        members = X[labels == j]
        if len(members) > 0:             # an empty cluster keeps its old centroid
            new[j] = members.mean(axis=0)
    return new

# the loop
def kmeans(X, init_centroids, max_iters=100, tol=1e-8):
    centroids = init_centroids.astype(float).copy()
    for i in range(max_iters):
        labels = assign(X, centroids)
        new = update(X, labels, centroids)
        shift = np.linalg.norm(new - centroids)
        centroids = new
        if shift < tol:                  # centroids stopped moving
            break
    labels = assign(X, centroids)
    inertia = np.sum((X - centroids[labels]) ** 2) # Inertia is the total squared distance from each point to its centroid.
    return centroids, labels, inertia, i + 1       # It's the number k-means is trying to minimise.

# For the comparison to mean anything, both must start from the same centroids
from sklearn.cluster import KMeans
if __name__ == '__main__':

    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal([0, 0], 1.0, (100, 2)),
        rng.normal([6, 6], 1.0, (100, 2)),
        rng.normal([0, 7], 1.0, (100, 2)),
    ])
    k = 3
    init = X[rng.choice(len(X), k, replace=False)]

    centroids, labels, inertia, iters = kmeans(X, init)
    sk = KMeans(n_clusters=k, init=init, n_init=1, algorithm="lloyd").fit(X)

    print("iterations:", iters, "sk:", sk.n_iter_)
    print("labels agree:", (labels == sk.labels_).mean())
    print("max centroid diff:", np.abs(centroids - sk.cluster_centers_).max())
    print("inertia:", inertia, "sk:", sk.inertia_)

    print("\n--- different starting points ---")
    for seed in range(10):
        init_rng = np.random.default_rng(seed)
        init = X[init_rng.choice(len(X), k, replace=False)]
        centroids, labels, inertia, iters = kmeans(X, init)
        print(seed, "iters:", iters, "inertia:", round(inertia, 1))

    print("\n--- seed 2: the bad run ---")
    init_rng = np.random.default_rng(2)
    init = X[init_rng.choice(len(X), k, replace=False)]
    centroids, labels, inertia, iters = kmeans(X, init)

    print("starting centroids:\n", np.round(init, 2))
    print("final centroids:\n", np.round(centroids, 2))
    print("cluster sizes:", np.bincount(labels, minlength=k))


    print("\n--- hand-picked starting points ---")
    starts = {
        "two in blob (0,0), one in (6,6)": [[0, 0], [0.5, 0.5], [6, 6]],
        "two in blob (0,0), one in (0,7)": [[0, 0], [0.5, 0.5], [0, 7]],
        "all three in blob (0,0)": [[0, 0], [0.3, 0.3], [-0.3, 0.2]],
        "two almost identical, one in (6,6)": [[0, 0], [0.01, 0.01], [6, 6]],
    }

    for name, init in starts.items():
        centroids, labels, inertia, iters = kmeans(X, np.array(init, dtype=float))
        print(name, "| iters:", iters, "| inertia:", round(inertia, 1))
        print("  centroids:", np.round(centroids, 2).tolist())
        print("  cluster sizes:", np.bincount(labels, minlength=3))



    import matplotlib.pyplot as plt

    plt.scatter(X[:, 0], X[:, 1], s=10)
    plt.title("The 300 points k-means gets to see")
    plt.savefig("images/kmeans_points.png", dpi=150)
    plt.show()

    colors = np.array(["tab:blue", "tab:green", "tab:orange"])
    plt.scatter(X[:, 0], X[:, 1], c=colors[labels], s=10)
    plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=100)
    plt.savefig("images/kmeans_good_start.png", dpi=150)
    plt.show()

    print("\n--- k = 2 on the three-blob data ---")
    k2 = 2
    for seed in range(4):
        init_rng = np.random.default_rng(seed)
        init = X[init_rng.choice(len(X), k2, replace=False)]
        centroids, labels, inertia, iters = kmeans(X, init)
        print(seed, "inertia:", round(inertia, 1))
        print("  centroids:", np.round(centroids, 2).tolist())
        print("  cluster sizes:", np.bincount(labels, minlength=k2))

        # plt.scatter(X[:, 0], X[:, 1], c=labels, s=10)
        # plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=100)
        # plt.show()

    print("\n--- kmeans_bad_start ---")
    init = np.array([[0, 0], [0.5, 0.5], [0, 7]], dtype=float)
    centroids, labels, inertia, iters = kmeans(X, init)

    colors = np.array(["tab:blue", "tab:green", "tab:orange"])
    plt.scatter(X[:, 0], X[:, 1], c=colors[labels], s=10)
    plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=100)
    plt.title(f"two in (0,0), one in (0,7): inertia {inertia:.0f}")
    plt.savefig("images/kmeans_bad_start.png", dpi=150)
    plt.show()

