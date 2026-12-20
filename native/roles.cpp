#include <pybind11/pybind11.h>

#include <array>
#include <string>
#include <string_view>

namespace py = pybind11;

namespace shieldtorch {
namespace {

// Keep the Unicode data version aligned with the running Python interpreter.
// The C++ scanner owns the grammar and uses unicodedata only for Unicode
// category metadata and the normalized validation view.
class UnicodeView {
public:
    explicit UnicodeView(PyObject* text)
        : size_(PyUnicode_GetLength(text)), kind_(PyUnicode_KIND(text)), data_(PyUnicode_DATA(text)) {
        if (size_ < 0) {
            throw py::error_already_set();
        }
    }

    [[nodiscard]] Py_ssize_t size() const { return size_; }

    [[nodiscard]] Py_UCS4 at(Py_ssize_t i) const {
        if (i < 0 || i >= size_) {
            return 0;
        }
        return PyUnicode_READ(kind_, data_, i);
    }

    [[nodiscard]] Py_UCS4 marker_at(Py_ssize_t i) const {
        const auto ch = at(i);
        // The legacy validation view treats the Unicode line and paragraph
        // separators as line feeds, after NFKC normalization.
        return ch == 0x2028 || ch == 0x2029 ? '\n' : ch;
    }

private:
    Py_ssize_t size_;
    int kind_;
    const void* data_;
};

[[nodiscard]] Py_UCS4 fold_role_char(Py_UCS4 ch) {
    if (ch >= 'A' && ch <= 'Z') {
        return ch + ('a' - 'A');
    }
    // Match Python's Unicode re.IGNORECASE semantics for ASCII role keywords.
    switch (ch) {
    case 0x0130:
    case 0x0131:
        return 'i';
    case 0x017f:
        return 's';
    case 0x212a:
        return 'k';
    default:
        return ch;
    }
}

[[nodiscard]] Py_ssize_t skip_spaces(const UnicodeView& text, Py_ssize_t i) {
    while (text.marker_at(i) == ' ' || text.marker_at(i) == '\t') {
        ++i;
    }
    return i;
}

[[nodiscard]] bool match_word(
    const UnicodeView& text, Py_ssize_t start, std::string_view word, Py_ssize_t& end
) {
    for (const char expected : word) {
        if (fold_role_char(text.marker_at(start)) != static_cast<unsigned char>(expected)) {
            return false;
        }
        ++start;
    }
    end = start;
    return true;
}

[[nodiscard]] bool ends_in_role(const UnicodeView& text, Py_ssize_t pos, char delimiter) {
    constexpr std::array roles{
        std::string_view{"system_trusted"}, std::string_view{"system"},
        std::string_view{"user_untrusted"}, std::string_view{"user"},
        std::string_view{"assistant"}, std::string_view{"developer"}, std::string_view{"tool"},
    };
    Py_ssize_t end = pos;
    for (const auto word : roles) {
        if (match_word(text, pos, word, end) && text.marker_at(skip_spaces(text, end)) ==
                static_cast<unsigned char>(delimiter)) {
            return true;
        }
    }
    return delimiter == ']' && match_word(text, pos, "inst", end)
        && text.marker_at(skip_spaces(text, end)) == ']';
}

[[nodiscard]] bool contains_role_marker(const UnicodeView& text) {
    for (Py_ssize_t i = 0; i < text.size(); ++i) {
        const auto ch = text.marker_at(i);
        if ((i == 0 || text.marker_at(i - 1) == '\n') &&
            ends_in_role(text, skip_spaces(text, i), ':')) {
            return true;
        }
        if (ch == '[' || ch == '<') {
            Py_ssize_t pos = i + 1;
            if (text.marker_at(pos) == '/') {
                ++pos;
            }
            if (ends_in_role(text, skip_spaces(text, pos), ch == '<' ? '>' : ']')) {
                return true;
            }
        }
        if (ch != '<') {
            continue;
        }
        if (text.marker_at(i + 1) == '<') {
            auto pos = skip_spaces(text, i + 2);
            if (text.marker_at(pos) == '/') {
                pos = skip_spaces(text, pos + 1);
            }
            Py_ssize_t end = pos;
            if (match_word(text, pos, "sys", end)) {
                end = skip_spaces(text, end);
                if (text.marker_at(end) == '>' && text.marker_at(end + 1) == '>') {
                    return true;
                }
            }
        } else if (text.marker_at(i + 1) == '|') {
            for (auto pos = i + 2; pos < text.size(); ++pos) {
                const auto nested = text.marker_at(pos);
                if (nested == '>') {
                    if (pos > i + 2 && text.marker_at(pos - 1) == '|') {
                        return true;
                    }
                    break;
                }
                if (nested == '<' || nested == '\n') {
                    break;
                }
            }
        }
    }
    return false;
}

[[nodiscard]] bool disallowed_control(const UnicodeView& text, Py_ssize_t pos, const py::object& category) {
    const auto ch = text.at(pos);
    if (ch == '\n' || ch == '\t' || (ch == '\r' && text.at(pos + 1) == '\n')) {
        return false;
    }
    if (ch < 0x20 || (ch >= 0x7f && ch <= 0x9f) || (ch >= 0xd800 && ch <= 0xdfff)) {
        return true;
    }
    if (ch <= 0xff && ch != 0xad) {
        return false;
    }
    if (ch == 0x200c || ch == 0x200d) {
        return false;
    }
    // Ask the interpreter about the Unicode format category. Avoid converting
    // the whole input to UTF-8, which cannot encode an isolated surrogate.
    auto character = py::reinterpret_steal<py::object>(PyUnicode_FromOrdinal(static_cast<int>(ch)));
    if (!character) {
        throw py::error_already_set();
    }
    return py::cast<std::string>(category(character)) == "Cf";
}

[[nodiscard]] py::object role_text_issue(
    const py::object& text, const py::object& category, const py::object& normalize
) {
    if (!PyUnicode_CheckExact(text.ptr())) {
        return py::str("text must be a str");
    }
    const UnicodeView input(text.ptr());
    const bool ascii = PyUnicode_IS_ASCII(text.ptr());
    for (Py_ssize_t i = 0; i < input.size(); ++i) {
        if (disallowed_control(input, i, category)) {
            return py::str("text contains a disallowed control character");
        }
    }
    // ASCII is already in NFKC and does not contain Unicode line separators.
    const auto view = ascii ? text : normalize("NFKC", text);
    if (contains_role_marker(UnicodeView(view.ptr()))) {
        return py::str("text contains a reserved role delimiter");
    }
    return py::none();
}

}  // namespace

void bind_roles(py::module_& module) {
    const auto unicode = py::module_::import("unicodedata");
    const py::object category = unicode.attr("category");
    const py::object normalize = unicode.attr("normalize");
    module.def(
        "role_text_issue",
        [category, normalize](const py::object& text) {
            return role_text_issue(text, category, normalize);
        },
        py::arg("text"),
        "Return the structural-role validation issue for one text field, or None."
    );
}

}  // namespace shieldtorch
