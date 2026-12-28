#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "http_body.h"

typedef struct {
    char *buf;
    int cap;
    const char *wire;
    int wire_len;
    int wire_pos;
    int max_chunk;
} mock_stream_t;

static int mock_ensure(void *ctx, int need, char **out_buf) {
    mock_stream_t *m = (mock_stream_t *)ctx;
    if (m->buf && need <= m->cap) {
        *out_buf = m->buf;
        return 0;
    }
    int newcap = m->cap ? m->cap : 65536;
    while (newcap < need) newcap *= 2;
    char *nb = (char *)realloc(m->buf, (size_t)newcap);
    if (!nb) return -1;
    m->buf = nb;
    m->cap = newcap;
    *out_buf = nb;
    return 0;
}

static int mock_recv(void *ctx, char *dst, int cap) {
    mock_stream_t *m = (mock_stream_t *)ctx;
    int rem = m->wire_len - m->wire_pos;
    if (rem <= 0) return 0;
    int take = rem;
    if (take > cap) take = cap;
    if (m->max_chunk > 0 && take > m->max_chunk) take = m->max_chunk;
    memcpy(dst, m->wire + m->wire_pos, (size_t)take);
    m->wire_pos += take;
    return take;
}

static int fails = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        fails++; \
    } \
} while (0)

static void test_parse_headers(void) {
    int len = -99;
    const char *h1 = "POST /completion HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1234\r\n\r\n";
    CHECK(picolm_http_parse_content_length(h1, strstr(h1, "\r\n\r\n"), &len) == 1 && len == 1234, "standard Content-Length");

    const char *h2 = "POST /completion HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-length: 98765\r\n\r\n";
    CHECK(picolm_http_parse_content_length(h2, strstr(h2, "\r\n\r\n"), &len) == 1 && len == 98765, "lowercase content-length");

    const char *h3 = "POST /completion HTTP/1.1\r\ncOnTeNt-LeNgTh:\t 42 \r\n\r\n";
    CHECK(picolm_http_parse_content_length(h3, strstr(h3, "\r\n\r\n"), &len) == 1 && len == 42, "mixed-case with tabs/trailing spaces");

    /* Body contains bogus "Content-Length: 5"; header has lowercase content-length: 90000. */
    const char *h4 = "POST /completion HTTP/1.1\r\ncontent-length: 90000\r\n\r\n{\"prompt\":\"Content-Length: 5\"}";
    CHECK(picolm_http_parse_content_length(h4, strstr(h4, "\r\n\r\n"), &len) == 1 && len == 90000, "ignores Content-Length in body");

    /* No Content-Length in headers, only in body. */
    const char *h5 = "POST /completion HTTP/1.1\r\nhost: 127.0.0.1\r\n\r\n{\"prompt\":\"Content-Length: 5\"}";
    CHECK(picolm_http_parse_content_length(h5, strstr(h5, "\r\n\r\n"), &len) == 0 && len == -1, "absent header ignores body");

    /* Zero length. */
    const char *h6 = "POST /completion HTTP/1.1\r\ncontent-length: 0\r\n\r\n";
    CHECK(picolm_http_parse_content_length(h6, strstr(h6, "\r\n\r\n"), &len) == 1 && len == 0, "zero content-length");

    /* Malformed / negative / oversized / conflicting duplicates. */
    const char *bad1 = "POST /completion HTTP/1.1\r\ncontent-length: -5\r\n\r\n";
    CHECK(picolm_http_parse_content_length(bad1, strstr(bad1, "\r\n\r\n"), &len) == -1, "reject negative");

    const char *bad2 = "POST /completion HTTP/1.1\r\ncontent-length: 12abc\r\n\r\n";
    CHECK(picolm_http_parse_content_length(bad2, strstr(bad2, "\r\n\r\n"), &len) == -1, "reject trailing garbage");

    const char *bad3 = "POST /completion HTTP/1.1\r\ncontent-length: 999999999\r\n\r\n";
    CHECK(picolm_http_parse_content_length(bad3, strstr(bad3, "\r\n\r\n"), &len) == -1, "reject oversized");

    const char *bad4 = "POST /completion HTTP/1.1\r\nContent-Length: 10\r\ncontent-length: 20\r\n\r\n";
    CHECK(picolm_http_parse_content_length(bad4, strstr(bad4, "\r\n\r\n"), &len) == -1, "reject conflicting duplicates");

    const char *dup_ok = "POST /completion HTTP/1.1\r\nContent-Length: 10\r\ncontent-length: 10\r\n\r\n";
    CHECK(picolm_http_parse_content_length(dup_ok, strstr(dup_ok, "\r\n\r\n"), &len) == 1 && len == 10, "allow identical duplicates");

    /* Prefix collision: X-Content-Length must not match. */
    const char *h7 = "POST /completion HTTP/1.1\r\nX-Content-Length: 5\r\ncontent-length: 77\r\n\r\n";
    CHECK(picolm_http_parse_content_length(h7, strstr(h7, "\r\n\r\n"), &len) == 1 && len == 77, "ignore X-Content-Length");
}

static void test_large_split_body(void) {
    /* Simulate Node.js fetch sending lowercase content-length with a 90 KB JSON body
     * where only headers + first 100 bytes arrived in the initial recv(). */
    const int body_len = 90000;
    char *body = (char *)malloc((size_t)body_len + 1);
    CHECK(body != NULL, "alloc large body");
    memcpy(body, "{\"prompt\":\"Content-Length: 5 ", 29);
    for (int i = 29; i < body_len - 2; i++) body[i] = (char)('a' + (i % 26));
    body[body_len - 2] = '"';
    body[body_len - 1] = '}';
    body[body_len] = '\0';

    char hdr[256];
    int hlen = snprintf(hdr, sizeof(hdr),
        "POST /completion HTTP/1.1\r\nhost: 127.0.0.1:8080\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n",
        body_len);

    mock_stream_t ms;
    memset(&ms, 0, sizeof(ms));
    ms.cap = 65536;
    ms.buf = (char *)malloc((size_t)ms.cap);
    ms.wire = body;
    ms.wire_len = body_len;
    ms.wire_pos = 100;      /* first 100 body bytes arrived with headers */
    ms.max_chunk = 4096;    /* remaining bytes arrive in 4 KB TCP segments */

    memcpy(ms.buf, hdr, (size_t)hlen);
    memcpy(ms.buf + hlen, body, 100);
    ms.buf[hlen + 100] = '\0';

    int got = picolm_http_read_body(&ms.buf, hlen + 100, mock_ensure, mock_recv, &ms);
    CHECK(got == body_len, "read full 90KB body with lowercase content-length");
    char *got_body = strstr(ms.buf, "\r\n\r\n") + 4;
    CHECK(memcmp(got_body, body, (size_t)body_len) == 0 && got_body[body_len] == '\0', "90KB body bytes exact & NUL-terminated");

    /* Headers-only first packet (0 body bytes arrived yet). */
    ms.wire_pos = 0;
    memcpy(ms.buf, hdr, (size_t)hlen);
    ms.buf[hlen] = '\0';
    got = picolm_http_read_body(&ms.buf, hlen, mock_ensure, mock_recv, &ms);
    CHECK(got == body_len, "read full 90KB body when initial recv held headers only");
    got_body = strstr(ms.buf, "\r\n\r\n") + 4;
    CHECK(memcmp(got_body, body, (size_t)body_len) == 0 && got_body[body_len] == '\0', "headers-only split body exact");

    /* Truncated stream (client disconnects halfway) must return -1. */
    ms.wire_len = 5000;
    ms.wire_pos = 0;
    memcpy(ms.buf, hdr, (size_t)hlen);
    ms.buf[hlen] = '\0';
    got = picolm_http_read_body(&ms.buf, hlen, mock_ensure, mock_recv, &ms);
    CHECK(got == -1, "truncated stream returns -1");

    /* Pipelined extra bytes already in buffer are clipped to Content-Length. */
    const char *piped = "POST /completion HTTP/1.1\r\ncontent-length: 2\r\n\r\n{}GET /health HTTP/1.1\r\n\r\n";
    int plen = (int)strlen(piped);
    memcpy(ms.buf, piped, (size_t)plen + 1);
    got = picolm_http_read_body(&ms.buf, plen, mock_ensure, mock_recv, &ms);
    got_body = strstr(ms.buf, "\r\n\r\n") + 4;
    CHECK(got == 2 && strcmp(got_body, "{}") == 0, "pipelined bytes clipped to Content-Length");

    /* Invalid Content-Length returns -2. */
    const char *inv = "POST /completion HTTP/1.1\r\ncontent-length: bogus\r\n\r\n{}";
    int ilen = (int)strlen(inv);
    memcpy(ms.buf, inv, (size_t)ilen + 1);
    got = picolm_http_read_body(&ms.buf, ilen, mock_ensure, mock_recv, &ms);
    CHECK(got == -2, "invalid content-length returns -2");

    free(ms.buf);
    free(body);
}

int main(void) {
    test_parse_headers();
    test_large_split_body();
    if (fails == 0) {
        printf("test_server_http: all passed\n");
        return 0;
    }
    fprintf(stderr, "test_server_http: %d failure(s)\n", fails);
    return 1;
}
