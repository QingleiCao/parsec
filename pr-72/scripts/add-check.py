"""add-check.py IN OUT: PaRSEC's dtd_test_simple_gemm.c plus a count of the GEMM kernels submitted
and a check of the result: C_end x == C_0 x + passes * A (B x) for a random x (one process)."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:60]); s = s.replace(a, b)
rep("static int TILE_FULL = -1;", "static int TILE_FULL = -1;\nstatic volatile long kernels = 0;")
rep("        status = cublasDgemm_v2(handle,\n", "        __sync_fetch_and_add(&kernels, 1);\n        status = cublasDgemm_v2(handle,\n")
rep("int main(int argc, char **argv)\n", r'''/* y += s * M x, M stored by tiles (one process, column-major tiles, tiles in column-major order) */
static void tiled_mv(parsec_matrix_block_cyclic_t *M, const double *mat, const double *x, double *y, double s)
{
    int mb = M->super.mb, nb = M->super.nb;
    for( int j = 0; j < M->super.nt; j++ )
        for( int i = 0; i < M->super.mt; i++ ) {
            size_t off = (size_t)((char*)parsec_data_copy_get_ptr(parsec_data_get_copy(
                             M->super.super.data_of(&M->super.super, i, j), 0)) - (char*)M->mat) / sizeof(double);
            const double *t = mat + off;
            for( int q = 0; q < nb; q++ )
                for( int p = 0; p < mb; p++ ) y[i * mb + p] += s * t[(size_t)q * mb + p] * x[j * nb + q];
        }
}

int main(int argc, char **argv)
''')
rep("    for( int r = 0; r < runs + 1; r++ ) {\n", '''    size_t csz = (size_t)dcC->super.nb_local_tiles * dcC->super.bsiz * sizeof(double);
    double *C0 = malloc(csz);
    memcpy(C0, dcC->mat, csz);
    for( int r = 0; r < runs + 1; r++ ) {
''')
rep("    // deactivate the alarm if it was set\n", '''    {
        double *x = calloc(N, sizeof(double)), *bx = calloc(K, sizeof(double));
        double *want = calloc(M, sizeof(double)), *got = calloc(M, sizeof(double)), err = 0., nrm = 0.;
        for( int i = 0; i < N; i++ ) x[i] = drand48() - 0.5;
        tiled_mv(dcB, dcB->mat, x, bx, 1.0);
        tiled_mv(dcA, dcA->mat, bx, want, (double)(runs + 1));
        tiled_mv(dcC, C0, x, want, 1.0);
        tiled_mv(dcC, dcC->mat, x, got, 1.0);
        for( int i = 0; i < M; i++ ) { err = fmax(err, fabs(got[i] - want[i])); nrm = fmax(nrm, fabs(want[i])); }
        long expected = (long)(runs + 1) * dcC->super.mt * dcC->super.nt * dcA->super.nt;
        fprintf(stderr, "CHECK kernels: %ld of %ld  relative error: %.2e  %s\\n", kernels, expected, err / nrm,
                (err / nrm < 1e-10 && kernels == expected) ? "CORRECT" : "WRONG");
    }
    // deactivate the alarm if it was set
''')
if "#include <math.h>" not in s: s = "#include <math.h>\n" + s
open(sys.argv[2], "w").write(s)
