/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* The parameter files given with -am: their values replace those of the default
 * files, the first file given wins, a file that does not exist is skipped, and
 * the environment and --mca keep priority over all the files. */

#include "parsec/runtime.h"
#include "parsec/utils/mca_param.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void write_file(char *name, size_t size, const char *what, const char *lines)
{
    FILE *f;
    snprintf(name, size, "param_files.%s.%ld", what, (long)getpid());
    f = fopen(name, "w");
    assert(NULL != f);
    fputs(lines, f);
    fclose(f);
}

static int check(const char *name, int expected)
{
    int value = -1;
    parsec_mca_param_reg_int_name("test", name, "A parameter of the test of -am", false, false, 0, &value);
    if( expected == value ) return 0;
    fprintf(stderr, "test_%s is %d, expected %d\n", name, value, expected);
    return 1;
}

int main(int argc, char *argv[])
{
    char defaults[64], first[64], second[64], files[256];
    char *pargs[] = { argv[0], "-am", files, "--mca", "test_command", "4", NULL }, **pargv = pargs;
    int pargc = 6, nb_errors = 0;
    parsec_context_t *parsec;

    (void)argc;
    write_file(defaults, sizeof(defaults), "defaults", "test_default = 1\ntest_first = 1\n");
    write_file(first, sizeof(first), "first",
               "test_first = 2\ntest_both = 2\ntest_environment = 2\ntest_command = 2\n");
    write_file(second, sizeof(second), "second", "test_both = 3\ntest_second = 3\n");
    snprintf(files, sizeof(files), "%s:%s:param_files.none", first, second);
    setenv("PARSEC_MCA_mca_param_files", defaults, 1);
    setenv("PARSEC_MCA_test_environment", "5", 1);

    parsec = parsec_init(1, &pargc, &pargv);
    assert(NULL != parsec);

    nb_errors += check("nowhere", 0);
    nb_errors += check("default", 1);
    nb_errors += check("first", 2);
    nb_errors += check("both", 2);
    nb_errors += check("second", 3);
    nb_errors += check("command", 4);
    nb_errors += check("environment", 5);

    parsec_fini(&parsec);
    unlink(defaults);
    unlink(first);
    unlink(second);
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
