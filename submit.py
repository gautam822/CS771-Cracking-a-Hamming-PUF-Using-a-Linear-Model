import numpy as np
from sklearn.svm import LinearSVC

################################
# Non Editable Region Starting #
################################
def my_map( X ):
################################
#  Non Editable Region Ending  #
################################

    # Transform binary {0,1} challenge bits to {-1,+1}
    # d_i = 1 - 2*c_i
    D = 1 - 2 * X  # shape (n, 32)

    # Separate even-indexed and odd-indexed columns
    # E = {0, 2, 4, ..., 30}  →  16 columns
    # O = {1, 3, 5, ..., 31}  →  16 columns
    D_even = D[:, 0::2]   # shape (n, 16)
    D_odd  = D[:, 1::2]   # shape (n, 16)

    # Compute all 16×16 = 256 even-odd cross products (quadratic features)
    # Using broadcasting: (n,16,1) * (n,1,16) → (n,16,16) → reshape to (n,256)
    quad = (D_even[:, :, None] * D_odd[:, None, :]).reshape(X.shape[0], -1)

    # Concatenate quadratic (256) + linear (32) = 288 features
    return np.hstack([quad, D])   # shape (n, 288)


################################
# Non Editable Region Starting #
################################
def my_params():
################################
#  Non Editable Region Ending  #
################################

    # Best hyperparameters from Part 4 experiments
    # C=1.0 gives 99.68% accuracy with fast training time
    # squared_hinge is 17x faster than hinge with same accuracy
    # L2 penalty is default and stable
    return {
        'C': 1.0,
        'loss': 'squared_hinge',
        'penalty': 'l2',
        'max_iter': 10000
    }
