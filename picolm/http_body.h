#ifndef PICOLM_HTTP_BODY_H
#define PICOLM_HTTP_BODY_H

#include <stddef.h>
#include <string.h>

/* Maximum accepted HTTP POST body length (64 MiB). Keeps header_off + len + 1
 * well below INT_MAX while comfortably holding 1M+ token prompts. */
#define PICOLM_HTTP_MAX_BODY_LEN (64 * 1024 * 1024)

/* Case-insensitive ASCII prefix match (portable across POSIX and MSVC). */
static inline int picolm_http_ieq_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return 0;
    }
    return 1;
}

/* Parse Content-Length strictly within the HTTP header block [buf, hdr_end).
 * Skips the request line so only header lines are matched.
 * Returns:
 *   1 if found and valid (*out_len in [0, PICOLM_HTTP_MAX_BODY_LEN])
 *   0 if absent (*out_len = -1)
 *  -1 if malformed, negative, > PICOLM_HTTP_MAX_BODY_LEN, or conflicting duplicates. */
static inline int picolm_http_parse_content_length(const char *buf, const char *hdr_end, int *out_len) {
    if (out_len) *out_len = -1;
    if (!buf || !hdr_end || hdr_end <= buf) return 0;

    /* Skip request line ("METHOD /path HTTP/1.1\r\n"). */
    const char *p = buf;
    while (p + 1 < hdr_end && !(p[0] == '\r' && p[1] == '\n')) p++;
    if (p + 2 > hdr_end) return 0;
    p += 2;

    int found = 0;
    int parsed_val = -1;

    while (p < hdr_end) {
        const char *line_end = p;
        while (line_end + 1 < hdr_end && !(line_end[0] == '\r' && line_end[1] == '\n')) {
            line_end++;
        }
        /* Last header line runs up to hdr_end (which points at the "\r\n\r\n" separator). */
        if (line_end + 1 >= hdr_end) line_end = hdr_end;

        size_t line_len = (size_t)(line_end - p);
        if (line_len >= 15 && picolm_http_ieq_n(p, "content-length:", 15)) {
            const char *v = p + 15;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            if (v >= line_end || *v < '0' || *v > '9') return -1;

            long long acc = 0;
            while (v < line_end && *v >= '0' && *v <= '9') {
                acc = acc * 10 + (*v - '0');
                if (acc > PICOLM_HTTP_MAX_BODY_LEN) return -1;
                v++;
            }
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            if (v != line_end) return -1;

            if (found && parsed_val != (int)acc) return -1;
            found = 1;
            parsed_val = (int)acc;
        }

        if (line_end >= hdr_end) break;
        p = line_end + 2;
    }

    if (found) {
        if (out_len) *out_len = parsed_val;
        return 1;
    }
    return 0;
}

/* Callback types used by picolm_http_read_body() so both server.c and unit tests
 * exercise the exact same header-scan, buffer-growth, and multi-read loop. */
typedef int (*picolm_http_ensure_fn)(void *ctx, int need, char **out_buf);
typedef int (*picolm_http_recv_fn)(void *ctx, char *dst, int cap);

/* Read the full HTTP request body following "\r\n\r\n" in *buf_io (which already
 * holds `header_len` NUL-terminated bytes).
 * Returns:
 *   >= 0 : total body bytes now NUL-terminated at (*buf_io + body_off)
 *   -1   : I/O EOF/error or allocation failure
 *   -2   : malformed/oversized/conflicting Content-Length header */
static inline int picolm_http_read_body(char **buf_io, int header_len,
                                        picolm_http_ensure_fn ensure_fn,
                                        picolm_http_recv_fn recv_fn, void *ctx) {
    if (!buf_io || !*buf_io || header_len < 0) return -1;
    char *buf = *buf_io;

    char *hdr_end = strstr(buf, "\r\n\r\n");
    if (!hdr_end) return 0;

    int content_length = -1;
    int cl_rc = picolm_http_parse_content_length(buf, hdr_end, &content_length);
    if (cl_rc < 0) return -2;

    int body_off = (int)(hdr_end - buf) + 4;
    int have = header_len - body_off;
    if (have < 0) have = 0;

    if (cl_rc == 1) {
        if (have >= content_length) {
            buf[body_off + content_length] = '\0';
            return content_length;
        }
        if (!ensure_fn || !recv_fn) return -1;
        if (body_off > PICOLM_HTTP_MAX_BODY_LEN || content_length > PICOLM_HTTP_MAX_BODY_LEN) return -2;
        if (ensure_fn(ctx, body_off + content_length + 1, &buf) != 0) return -1;
        *buf_io = buf;
        int remaining = content_length - have;
        while (remaining > 0) {
            int n = recv_fn(ctx, buf + body_off + have, remaining);
            if (n <= 0) return -1;
            have += n;
            remaining -= n;
        }
        buf[body_off + have] = '\0';
        return have;
    }

    /* No Content-Length header: keep whatever body bytes are already buffered. */
    return have;
}

#endif /* PICOLM_HTTP_BODY_H */
