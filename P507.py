import math

def transpose(matrix):
    rows = len(matrix)
    cols = len(matrix[0])
    result = []
    
    for j in range(cols):
        new_row = []
        for i in range(rows):
            new_row.append(matrix[i][j])
        result.append(new_row)
        
    return result


def matmul(A, B):
    result = []
    for i in range(len(A)):
        row = []
        for j in range(len(B[0])):
            sum_val = 0
            for k in range(len(B)):
                sum_val += A[i][k] * B[k][j]
            row.append(sum_val)
        result.append(row)
    return result


def scalar_divide(matrix, scalar):
    result = []
    for row in matrix:
        new_row = []
        for val in row:
            new_row.append(val / scalar)
        result.append(new_row)
    return result


def softmax_rowwise(matrix):
    result = []
    
    for row in matrix:
        # Numerical stability trick
        max_val = max(row)
        exp_row = []
        for val in row:
            exp_row.append(math.exp(val - max_val))
        
        sum_exp = sum(exp_row)
        
        softmax_row = []
        for val in exp_row:
            softmax_row.append(val / sum_exp)
        
        result.append(softmax_row)
        
    return result




def attention(Q, K, V, d_k):
    
    
    K_T = transpose(K)
    scores = matmul(Q, K_T)
    

    scaled_scores = scalar_divide(scores, math.sqrt(d_k))
    
  
    attention_weights = softmax_rowwise(scaled_scores)
    
 
    output = matmul(attention_weights, V)
    
    print("Attention Weights:")
    for row in attention_weights:
        print(row)
        
    return output




d_k = 2

Q = [[1, 0],
     [0, 1]]

K = [[1, 0],
     [0, 1]]

V = [[10, 0],
     [0, 20]]

output = attention(Q, K, V, d_k)

print("\nAttention Output:")
for row in output:
    print(row)
 