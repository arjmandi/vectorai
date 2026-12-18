// The relative position indices are monotone along a row. One writer owns
// every occupied bucket. Unused buckets have already been initialized to zero.
const uint pos = thread_position_in_grid.x;
const uint width = delta_shape[3];
const uint row = pos / width;
const uint at = pos % (indices_shape[2] * width);
const uint bucket = indices[at];
if (pos % width == 0 || indices[at - 1] != int(bucket)) {
    float sum = float(delta[pos]);
    for (uint j = 1; pos % width + j < width && indices[at + j] == int(bucket); ++j) {
        sum += float(delta[pos + j]);
    }
    result[row * columns[0] + bucket] = sum;
}
