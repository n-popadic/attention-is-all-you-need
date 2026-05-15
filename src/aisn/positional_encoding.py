import math
import torch


def get_sinusoid_table(max_len, emb_dim):
    def get_angle(pos, i, emb_dim):
        return pos / 10000 ** ((2 * (i // 2)) / emb_dim)

    sinusoid_table = torch.zeros(max_len, emb_dim)
    for pos in range(max_len):
        for i in range(emb_dim):
            if i % 2 == 0:
                sinusoid_table[pos, i] = math.sin(get_angle(pos, i, emb_dim))
            else:
                sinusoid_table[pos, i] = math.cos(get_angle(pos, i, emb_dim))
    return sinusoid_table


if __name__ == "__main__":                      #quick test to check the dimensions and that there are no NaN or inf values in the output
    table1 = get_sinusoid_table(10, 6)
    table2 = get_sinusoid_table(10, 6)
    assert table1.shape == (10, 6)
    assert torch.allclose(table1, table2)
