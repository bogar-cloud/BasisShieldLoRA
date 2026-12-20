#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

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

// Do not accept objects with __int__, __index__, or iteration side effects at
// the token boundary. In particular, PyLong_Check would also accept bool.
[[nodiscard]] std::int64_t exact_int(py::handle value, std::string_view field) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(field) + " must be a built-in int");
    }
    int overflow = 0;
    const auto parsed = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (overflow != 0) {
        throw py::value_error(std::string(field) + " is outside the int64 range");
    }
    if (PyErr_Occurred()) {
        throw py::error_already_set();
    }
    return static_cast<std::int64_t>(parsed);
}

class TokenField {
public:
    TokenField(py::handle field, const char* name)
        : field_(field), name_(name), tuple_(PyTuple_CheckExact(field.ptr())) {
        if (!tuple_ && !PyList_CheckExact(field.ptr())) {
            throw py::type_error(std::string(name_) + " must be a built-in list or tuple");
        }
    }

    [[nodiscard]] Py_ssize_t size() const noexcept {
        return tuple_ ? PyTuple_GET_SIZE(field_.ptr()) : PyList_GET_SIZE(field_.ptr());
    }

    [[nodiscard]] std::int64_t id_at(Py_ssize_t pos, std::int64_t vocab_size) const {
        auto* const item =
            tuple_ ? PyTuple_GET_ITEM(field_.ptr(), pos) : PyList_GET_ITEM(field_.ptr(), pos);
        const auto id = exact_int(py::handle(item), name_);
        if (id < 0 || id >= vocab_size) {
            throw py::value_error(std::string(name_) + " contains a token ID outside the vocabulary");
        }
        return id;
    }

private:
    py::handle field_;
    const char* name_;
    bool tuple_;
};

using TokenIds = std::vector<std::int64_t>;

[[nodiscard]] TokenIds read_ids(const TokenField& field, std::int64_t vocab_size) {
    TokenIds ids;
    ids.reserve(static_cast<std::size_t>(field.size()));
    for (Py_ssize_t i = 0; i < field.size(); ++i) {
        ids.push_back(field.id_at(i, vocab_size));
    }
    return ids;
}

// This represents an operator-selected model/chat template, not framing
// parsed from user input. The Python facade reuses it across independent calls.
class RoleTokenTemplate {
public:
    RoleTokenTemplate(
        py::handle vocab_size, py::handle system_prefix, py::handle system_to_user,
        py::handle user_to_assistant, py::handle reserved_ids
    ) : vocab_size_(exact_int(vocab_size, "vocab_size")) {
        if (vocab_size_ <= 0) {
            throw py::value_error("vocab_size must be positive");
        }
        const TokenField reserved(reserved_ids, "reserved_ids");
        if (reserved.size() == 0 || reserved.size() > vocab_size_) {
            throw py::value_error("reserved_ids must be a nonempty set of vocabulary IDs");
        }
        for (Py_ssize_t i = 0; i < reserved.size(); ++i) {
            if (!reserved_.insert(reserved.id_at(i, vocab_size_)).second) {
                throw py::value_error("reserved_ids must not contain duplicate token IDs");
            }
        }
        system_prefix_ = frame(system_prefix, "system_prefix");
        system_to_user_ = frame(system_to_user, "system_to_user");
        user_to_assistant_ = frame(user_to_assistant, "user_to_assistant");
    }

    [[nodiscard]] py::tuple build(
        py::handle system_ids, py::handle user_ids, py::handle policy, py::handle max_tokens
    ) const {
        if (!PyUnicode_CheckExact(policy.ptr())) {
            throw py::type_error("policy must be 'reject' or 'strip'");
        }
        const auto mode = py::cast<std::string>(policy);
        if (mode != "reject" && mode != "strip") {
            throw py::value_error("policy must be 'reject' or 'strip'");
        }
        const auto count = exact_int(max_tokens, "max_tokens");
        if (count <= 0 || count > std::numeric_limits<Py_ssize_t>::max()) {
            throw py::value_error("max_tokens must be a positive sequence size");
        }
        const auto limit = static_cast<std::size_t>(count);
        const TokenField system(system_ids, "SYSTEM_TRUSTED");
        const TokenField user(user_ids, "USER_UNTRUSTED");
        // Bound raw request work as well as limiting the final prompt.
        if (static_cast<std::size_t>(user.size()) > limit) {
            throw py::value_error("USER_UNTRUSTED token input exceeds max_tokens before filtering");
        }
        auto remaining = limit;
        const auto consume = [&remaining](std::size_t length) {
            if (length > remaining) {
                throw py::value_error("framed prompt exceeds max_tokens");
            }
            remaining -= length;
        };
        consume(system_prefix_.size());
        consume(static_cast<std::size_t>(system.size()));
        consume(system_to_user_.size());
        consume(user_to_assistant_.size());

        auto screened_system = read_ids(system, vocab_size_);
        if (std::any_of(screened_system.begin(), screened_system.end(),
                        [this](std::int64_t id) { return reserved_.contains(id); })) {
            throw py::value_error("SYSTEM_TRUSTED payload contains a reserved token ID");
        }
        TokenIds screened_user;
        screened_user.reserve(std::min(static_cast<std::size_t>(user.size()), remaining));
        for (Py_ssize_t i = 0; i < user.size(); ++i) {
            const auto id = user.id_at(i, vocab_size_);
            if (reserved_.contains(id)) {
                if (mode == "reject") {
                    throw py::value_error("USER_UNTRUSTED payload contains a reserved token ID");
                }
                continue;
            }
            consume(1);
            screened_user.push_back(id);
        }

        // Once screened, all structural IDs enter the output through these
        // distinct operator-supplied frame vectors, never either payload.
        py::tuple output(static_cast<Py_ssize_t>(limit - remaining));
        Py_ssize_t position = 0;
        const auto append = [&](const TokenIds& ids) {
            for (const auto id : ids) {
                output[position++] = py::int_(id);
            }
        };
        append(system_prefix_);
        append(screened_system);
        append(system_to_user_);
        append(screened_user);
        append(user_to_assistant_);
        return output;
    }

private:
    [[nodiscard]] TokenIds frame(py::handle src, const char* name) const {
        auto ids = read_ids(TokenField(src, name), vocab_size_);
        if (std::none_of(ids.begin(), ids.end(),
                         [this](std::int64_t id) { return reserved_.contains(id); })) {
            throw py::value_error(std::string(name) + " must contain a configured reserved token ID");
        }
        return ids;
    }

    std::int64_t vocab_size_;
    std::unordered_set<std::int64_t> reserved_;
    TokenIds system_prefix_;
    TokenIds system_to_user_;
    TokenIds user_to_assistant_;
};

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
    py::class_<RoleTokenTemplate>(module, "_RoleTokenTemplate")
        .def(
            py::init<py::handle, py::handle, py::handle, py::handle, py::handle>(),
            py::kw_only(),
            py::arg("vocab_size"), py::arg("system_prefix"), py::arg("system_to_user"),
            py::arg("user_to_assistant"), py::arg("reserved_ids")
        )
        .def(
            "build", &RoleTokenTemplate::build,
            py::arg("system_ids"), py::arg("user_ids"), py::kw_only(),
            py::arg("policy"), py::arg("max_tokens"),
            "Validate payload IDs and build a framed, immutable token sequence in C++."
        );
}

}  // namespace shieldtorch
