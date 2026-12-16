#include <parsec.h>
int main(int argc, char **argv) { parsec_context_t *ctx = parsec_init(1, &argc, &argv); if(!ctx) return 1; parsec_fini(&ctx); return 0; }
