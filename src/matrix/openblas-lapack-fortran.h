// matrix/openblas-lapack-fortran.h
//
// Minimal Fortran LAPACK prototypes used by Kaldi's HAVE_OPENBLAS path.
// Some distro OpenBLAS installs provide cblas.h without lapacke.h, while the
// linked libopenblas still exports the Fortran LAPACK symbols used below.

#ifndef KALDI_MATRIX_OPENBLAS_LAPACK_FORTRAN_H_
#define KALDI_MATRIX_OPENBLAS_LAPACK_FORTRAN_H_ 1

#include <stddef.h>

#ifdef LAPACK_FORTRAN_STRLEN_END
#define KALDI_OPENBLAS_STRLEN_ARGS_1 , size_t
#define KALDI_OPENBLAS_STRLEN_ARGS_2 , size_t, size_t
#else
#define KALDI_OPENBLAS_STRLEN_ARGS_1
#define KALDI_OPENBLAS_STRLEN_ARGS_2
#endif

extern "C" {

void stptri_(char *uplo, char *diag, int *n, float *ap, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_2);
void dtptri_(char *uplo, char *diag, int *n, double *ap, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_2);

void sgetrf_(int *m, int *n, float *a, int *lda, int *ipiv, int *info);
void dgetrf_(int *m, int *n, double *a, int *lda, int *ipiv, int *info);

void sgetri_(int *n, float *a, int *lda, int *ipiv, float *work, int *lwork,
             int *info);
void dgetri_(int *n, double *a, int *lda, int *ipiv, double *work, int *lwork,
             int *info);

void sgesvd_(char *jobu, char *jobvt, int *m, int *n, float *a, int *lda,
             float *s, float *u, int *ldu, float *vt, int *ldvt, float *work,
             int *lwork, int *info KALDI_OPENBLAS_STRLEN_ARGS_2);
void dgesvd_(char *jobu, char *jobvt, int *m, int *n, double *a, int *lda,
             double *s, double *u, int *ldu, double *vt, int *ldvt,
             double *work, int *lwork, int *info KALDI_OPENBLAS_STRLEN_ARGS_2);

void ssptri_(char *uplo, int *n, float *ap, int *ipiv, float *work, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_1);
void dsptri_(char *uplo, int *n, double *ap, int *ipiv, double *work, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_1);

void ssptrf_(char *uplo, int *n, float *ap, int *ipiv, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_1);
void dsptrf_(char *uplo, int *n, double *ap, int *ipiv, int *info
             KALDI_OPENBLAS_STRLEN_ARGS_1);

}  // extern "C"

#undef KALDI_OPENBLAS_STRLEN_ARGS_1
#undef KALDI_OPENBLAS_STRLEN_ARGS_2

#endif  // KALDI_MATRIX_OPENBLAS_LAPACK_FORTRAN_H_
