#include <cstddef>
#include <cmath>
#include <string.h>
#include <queue>

extern "C" {
    void bounded_BFS(float* img, uint8_t* lower_bound, uint8_t* upper_bound, uint8_t* output, int h, int w, int dilate_width) {
        const int directions[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        int16_t* life = new int16_t[h * w];
        memset(life, 0xFF, h * w * sizeof(int16_t));
        memcpy(output, lower_bound, h * w * sizeof(uint8_t));
        std::queue<std::pair<int,int>> q;
        for (int i = 0; i < h; ++i) for (int j = 0; j < w; ++j) {
            int idx = i * w + j;
            if (lower_bound[idx] > 0) {
                q.emplace(i, j);
                life[idx] = (int16_t)dilate_width;
            }
        }
        while (!q.empty()) {
            auto p = q.front(); q.pop();
            int i = p.first, j = p.second;
            int idx = i * w + j;
            output[idx] = 255;
            if (life[idx] <= 0) continue;
            for (int d = 0; d < 4; ++d) {
                int ni = i + directions[d][0], nj = j + directions[d][1];
                if (ni >= 0 && ni < h && nj >= 0 && nj < w) {
                    int nidx = ni * w + nj;
                    if (upper_bound[nidx] > 0 && life[nidx] < 0) {
                        float square_norm = (img[nidx * 3] - img[idx * 3]) * (img[nidx * 3] - img[idx * 3]) \
                            + (img[nidx * 3 + 1] - img[idx * 3 + 1]) * (img[nidx * 3 + 1] - img[idx * 3 + 1]) \
                            + (img[nidx * 3 + 2] - img[idx * 3 + 2]) * (img[nidx * 3 + 2] - img[idx * 3 + 2]);
                        if (square_norm < 64.0f) {  // 8.0f * 8.0f
                            life[nidx] = life[idx] - 1;
                            q.emplace(ni, nj);
        }}}}}
        delete[] life;
    }
}
