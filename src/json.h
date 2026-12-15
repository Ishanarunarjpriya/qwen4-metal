// A small JSON reader and writer, and a growable byte buffer. Objects keep the key order of the input,
// and js_dump writes them with ", " and ": " separators, the same as Python's json.dumps (Jinja's tojson
// and llama.cpp's tojson both use that form).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum { JS_NULL, JS_BOOL, JS_NUM, JS_STR, JS_ARR, JS_OBJ } js_type;

typedef struct js_value js_value;
struct js_value {
    js_type     type;
    char *      str;      // JS_STR bytes, NUL terminated
    size_t      len;
    bool        b;        // JS_BOOL
    bool        is_int;   // JS_NUM written without a fraction or exponent
    int64_t     i;        // JS_NUM as an integer (wrapping, like llama.cpp's int64)
    double      f;        // JS_NUM as a real
    js_value *  first;    // first child of an array or object
    js_value *  next;     // next sibling
    char *      key;      // member name, for objects
    size_t      key_len;
};

// parses one JSON value; NULL when the text is not JSON
js_value * js_parse(const char * text, size_t len);
void       js_free(js_value * v);

const js_value * js_get(const js_value * v, const char * key);   // object member
const js_value * js_at(const js_value * v, int i);               // array element
int              js_count(const js_value * v);                   // children of an array or object

const char * js_string(const js_value * v, const char * def);
double       js_number(const js_value * v, double def);
bool         js_bool(const js_value * v, bool def);

// returns malloc'ed text (NUL terminated); *len gets its length. Numbers come out the way llama.cpp and
// Python write them: integers as integers, reals in their shortest form (1.5, 1000.0, 1.5e-07).
char * js_dump(const js_value * v, size_t * len);

// growable byte buffer
typedef struct { char * p; size_t n, cap; } sbuf;

void   sb_init(sbuf * b);
void   sb_add(sbuf * b, const char * s, size_t n);
void   sb_puts(sbuf * b, const char * s);
void   sb_addf(sbuf * b, const char * fmt, ...);
void   sb_js_str(sbuf * b, const char * s, size_t n);   // adds a quoted, escaped JSON string
void   sb_reset(sbuf * b);
char * sb_take(sbuf * b, size_t * len);                 // hands over the buffer (NUL terminated)
