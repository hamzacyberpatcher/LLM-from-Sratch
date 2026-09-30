import torch

if __name__ == '__main__':

    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your(x^1)
        [0.55, 0.87, 0.66], # journey(x^2)
        [0.57, 0.85, 0.64], # starts(x^3)
        [0.22, 0.58, 0.33], # with(x^4)
        [0.77, 0.25, 0.10], # one(x^5)
        [0.05, 0.80, 0.55]] # step(x^6)
    )

    print('inputs')

    print(inputs)

    query = inputs[1]

    print(f'query: {query}')

    atten_scores_2 = torch.empty(inputs.shape[0])

    for i, x_i in enumerate(inputs):
        atten_scores_2[i] = torch.dot(query, x_i)

    print(f'attention scores before softmax: {atten_scores_2}')

    atten_scores_2 = torch.softmax(atten_scores_2, dim=0)

    print(f'attention scores before softmax: {atten_scores_2}')

    context_vec_2 = torch.zeros(query.shape)

    for i, x_i in enumerate(inputs):
        context_vec_2 += atten_scores_2[i] * x_i


    print(f'context vec: {context_vec_2}')



    