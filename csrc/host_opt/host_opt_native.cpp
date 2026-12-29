// SPDX-License-Identifier: Apache-2.0
// Adapted from boostkit/vllm !48 for NPUModelRunner. Commit only after validating
// the full batch. The caller owns request lists and Ascend's extra num_tokens mirror.
#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030B0000
#endif
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>

/* A free-threaded build removes the guarantee that one thread at a time
 * mutates these arrays. This helper does not take the per-object locks, so
 * refuse to compile there rather than race silently. */
#ifdef Py_GIL_DISABLED
#error "host_opt_native requires the GIL"
#endif

#define MAX_REQS 4096

typedef struct {
    PyObject *token;    /* borrowed; the value to append, or NULL to skip */
    int32_t position;
    int32_t value;
} Commit;

static int
format_is(const Py_buffer *v, const char *format, Py_ssize_t itemsize)
{
    const char *p = v->format;
    if (p == NULL || v->itemsize != itemsize) return 0;
    if (*p == '@' || *p == '=') ++p;
    return strcmp(p, format) == 0;
}

static int
overlap(const Py_buffer *a, const Py_buffer *b)
{
    uintptr_t x = (uintptr_t)a->buf, y = (uintptr_t)b->buf;
    if (!a->len || !b->len) return 0;
    return x <= y ? y - x < (uintptr_t)a->len
                  : x - y < (uintptr_t)b->len;
}

/* commit_arrays(token_ids, is_token_ids, num_tokens_no_spec,
 *               sampled, invalid, num_reqs, max_model_len)
 *
 * `sampled` is the per-request list of sampled ids under synchronous
 * scheduling, or None under asynchronous scheduling, in which case `invalid` is
 * the set of request indices to skip and the recorded value is the -1
 * placeholder. Exactly as the original loop.
 *
 * Returns a list of length num_reqs: the token object to append for each
 * request, or None where the original loop would have skipped it. Returns None
 * (the object) when anything is outside what this helper was reviewed for, in
 * which case nothing has been written.
 */
static PyObject *
commit_arrays(PyObject *unused, PyObject *args)
{
    PyObject *ids, *flags, *counts, *sampled, *invalid;
    Py_ssize_t n, maximum;
    Py_buffer a = {}, b = {}, c = {};
    Commit *plans = NULL;
    PyObject *placeholder = NULL, *result = NULL;
    int rejected = 0, failed = 0;
    (void)unused;

    if (!PyArg_ParseTuple(args, "OOOOOnn:commit_arrays",
                          &ids, &flags, &counts, &sampled, &invalid,
                          &n, &maximum)) return NULL;
    if (n < 0 || n > MAX_REQS || maximum < 0 || maximum > INT32_MAX) {
        Py_RETURN_NONE;
    }
    if (sampled == Py_None) {
        /* Asynchronous scheduling: `invalid` must be a set of plain ints. */
        if (!PySet_CheckExact(invalid)) Py_RETURN_NONE;
    } else if (!PyList_CheckExact(sampled)
               || PyList_Size(sampled) != n || invalid != Py_None) {
        Py_RETURN_NONE;
    }
    if (!PyObject_CheckBuffer(ids) || !PyObject_CheckBuffer(flags)
            || !PyObject_CheckBuffer(counts)) {
        Py_RETURN_NONE;
    }
    if (PyObject_GetBuffer(ids, &a, PyBUF_FORMAT | PyBUF_STRIDES) < 0) goto error;
    if (PyObject_GetBuffer(flags, &b, PyBUF_FORMAT | PyBUF_STRIDES) < 0) goto error;
    if (PyObject_GetBuffer(counts, &c, PyBUF_FORMAT | PyBUF_STRIDES) < 0) goto error;
    if (a.readonly || b.readonly || c.readonly
            || a.ndim != 2 || b.ndim != 2 || c.ndim != 1
            || !format_is(&a, "i", 4) || !format_is(&b, "?", 1)
            || !format_is(&c, "i", 4)
            || !PyBuffer_IsContiguous(&a, 'C')
            || !PyBuffer_IsContiguous(&b, 'C')
            || !PyBuffer_IsContiguous(&c, 'C')
            || a.shape[0] < n || b.shape[0] != a.shape[0]
            || b.shape[1] != a.shape[1] || c.shape[0] < n
            || overlap(&a, &b) || overlap(&a, &c) || overlap(&b, &c)) {
        rejected = 1;
        goto done;
    }

    result = PyList_New(n);
    if (result == NULL) goto error;
    if (n == 0) goto done;

    plans = (Commit *)PyMem_Calloc((size_t)n, sizeof(Commit));
    if (plans == NULL) {
        PyErr_NoMemory();
        goto error;
    }
    if (sampled == Py_None) {
        placeholder = PyLong_FromLong(-1);
        if (placeholder == NULL) goto error;
    }

    /* Phase one: decide and validate everything. No writes yet, so any
     * rejection below leaves all three buffers exactly as they were. */
    for (Py_ssize_t i = 0; i < n; ++i) {
        Commit *p = &plans[i];
        if (sampled == Py_None) {
            PyObject *index = PyLong_FromSsize_t(i);
            if (index == NULL) goto error;
            int discard = PySet_Contains(invalid, index);
            Py_DECREF(index);
            if (discard < 0) goto error;
            if (discard) continue;              /* skipped, token stays NULL */
            p->token = placeholder;
            p->value = -1;
        } else {
            PyObject *row = PyList_GetItem(sampled, i);   /* borrowed */
            if (row == NULL) goto error;
            if (!PyList_CheckExact(row) || PyList_Size(row) > 1) {
                rejected = 1;
                goto done;
            }
            if (PyList_Size(row) == 0) continue;          /* skipped */
            p->token = PyList_GetItem(row, 0);            /* borrowed */
            if (p->token == NULL) goto error;
            if (!PyLong_CheckExact(p->token)) {
                rejected = 1;
                goto done;
            }
            int overflow = 0;
            long long value = PyLong_AsLongLongAndOverflow(p->token, &overflow);
            if (PyErr_Occurred()) goto error;
            if (overflow || value < INT32_MIN || value > INT32_MAX) {
                rejected = 1;
                goto done;
            }
            p->value = (int32_t)value;
        }
        memcpy(&p->position, (char *)c.buf + i * c.strides[0], 4);
        if (p->position < 0 || p->position >= maximum
                || p->position >= a.shape[1]) {
            rejected = 1;
            goto done;
        }
    }

    /* Phase two: write. Nothing below can fail. */
    for (Py_ssize_t i = 0; i < n; ++i) {
        Commit *p = &plans[i];
        if (p->token == NULL) continue;
        int32_t end = p->position + 1;
        memcpy((char *)a.buf + i * a.strides[0] + (Py_ssize_t)p->position * 4, &p->value, 4);
        *((char *)b.buf + i * b.strides[0] + p->position) = 1;
        memcpy((char *)c.buf + i * c.strides[0], &end, 4);
    }

    /* Phase three: report what the caller must append. PyList_SetItem steals a
     * reference, and the list was created with the right size, so this cannot
     * fail for an index already in range. */
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *token = plans[i].token;
        if (token == NULL) token = Py_None;
        Py_INCREF(token);
        PyList_SetItem(result, i, token);
    }

done:
    PyMem_Free(plans);
    Py_XDECREF(placeholder);
    if (a.obj) PyBuffer_Release(&a);
    if (b.obj) PyBuffer_Release(&b);
    if (c.obj) PyBuffer_Release(&c);
    if (failed) {
        Py_XDECREF(result);
        return NULL;
    }
    if (rejected) {
        Py_XDECREF(result);
        Py_RETURN_NONE;
    }
    return result;

error:
    failed = 1;
    goto done;
}

// FIA consumes cumulative query ends and individual sequence lengths as
// host lists. The runner already uploaded the exact query boundaries.
static PyObject *build_metadata(PyObject *, PyObject *args) {
    PyObject *q, *kv;
    int total, max_query, threshold;
    if (!PyArg_ParseTuple(args, "OOiii:build_metadata", &q, &kv, &total, &max_query, &threshold))
        return nullptr;
    Py_buffer a = {}, b = {};
    if (PyObject_GetBuffer(q, &a, PyBUF_FORMAT | PyBUF_STRIDES) < 0)
        return nullptr;
    if (PyObject_GetBuffer(kv, &b, PyBUF_FORMAT | PyBUF_STRIDES) < 0) {
        PyBuffer_Release(&a);
        return nullptr;
    }
    const auto build = [&]() -> PyObject * {
        if (a.ndim != 1 || b.ndim != 1 || a.shape[0] != b.shape[0] + 1 ||
            b.shape[0] <= 0 || b.shape[0] > MAX_REQS || !format_is(&a, "i", 4) ||
            !format_is(&b, "i", 4) || !PyBuffer_IsContiguous(&a, 'C') ||
            !PyBuffer_IsContiguous(&b, 'C') || total < 0 || threshold < 1) {
            Py_RETURN_NONE;
        }
        const auto n = b.shape[0];
        int32_t prev;
        memcpy(&prev, a.buf, sizeof(prev));
        if (prev != 0) Py_RETURN_NONE;
        PyObject *ends = PyList_New(n), *lengths = PyList_New(n);
        if (!ends || !lengths) {
            Py_XDECREF(ends);
            Py_XDECREF(lengths);
            return nullptr;
        }
        Py_ssize_t decodes = n;
        int decode_tokens = total;
        for (Py_ssize_t i = 0; i < n; ++i) {
            int32_t end, len;
            memcpy(&end, static_cast<char *>(a.buf) + (i + 1) * sizeof(end), sizeof(end));
            memcpy(&len, static_cast<char *>(b.buf) + i * sizeof(len), sizeof(len));
            if (end < prev || len < 0) {
                Py_DECREF(ends);
                Py_DECREF(lengths);
                Py_RETURN_NONE;
            }
            if (decodes == n && max_query > threshold && end - prev > threshold) {
                decodes = i;
                decode_tokens = prev;
            }
            PyObject *qe = PyLong_FromLong(end), *kl = PyLong_FromLong(len);
            if (!qe || !kl) {
                Py_XDECREF(qe);
                Py_XDECREF(kl);
                Py_DECREF(ends);
                Py_DECREF(lengths);
                return nullptr;
            }
            PyList_SetItem(ends, i, qe);
            PyList_SetItem(lengths, i, kl);
            prev = end;
        }
        return Py_BuildValue("((nnii)NN)", decodes, n - decodes, decode_tokens,
                             total - decode_tokens, ends, lengths);
    };
    PyObject *result = build();
    PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    return result;
}

static PyMethodDef methods[] = {
    {"build_metadata", build_metadata, METH_VARARGS,
     "Return the FIA decode split, cumulative query ends and KV lengths."},
    {"commit_arrays", commit_arrays, METH_VARARGS,
     "Write the sampled token into the three CPU arrays and report what to "
     "append, or None to run the original loop."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_host_opt_native", NULL, -1, methods,
    NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC
PyInit__host_opt_native(void)
{
    return PyModule_Create(&module);
}
