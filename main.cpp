#include <vector>
#include <cstdio>

float get_acceleration(int i, const std::vector<float>& x, float t) {
    // Example acceleration function: simple harmonic motion
    return -x[i];
}

int main() {
    std::vector<float> x = {1, 0, 0};
    std::vector<float> v = {0, 0, 0};

    float dt = 0.01f;
    float t_max = 1.0f;
    for (float t = 0.0f; t < t_max; t += dt) {
        for (int i = 0; i < x.size(); ++i) {
            v[i] += get_acceleration(i, x, t) * dt;
            x[i] += v[i] * dt;
        }   
        printf("Time: %.2f, Positions: ", t);
        for (const auto& pos : x) {
            printf("%.2f ", pos);
        }
        printf("\n");
    }
}