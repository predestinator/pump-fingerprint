// Feeds the test vectors through the generated header and counts mismatches
// with the Python model. Built and run by test/test_firmware.py.
#include <stdio.h>
#include <stdlib.h>
#include "pump_model.h"

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r");
    if (!f) return 2;
    float x[PF_FEATURES], expected;
    int rows = 0, wrong = 0;
    while (1) {
        for (int i = 0; i < PF_FEATURES; i++)
            if (fscanf(f, "%f,", &x[i]) != 1) goto done;
        if (fscanf(f, "%f", &expected) != 1) break;
        rows++;
        if (pf_classify(x) != (int)expected) wrong++;
    }
done:
    fclose(f);
    printf("%d %d\n", rows, wrong);
    return 0;
}
