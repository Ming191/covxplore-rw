from covxplore.driver.validator import DriverContractValidator

v = DriverContractValidator()

def errors(body):
    return {i.code for i in v.validate(body) if i.severity == "ERROR"}

def test_reject_default_xmlelement():
    assert "TINYXML2_XMLELEMENT_DEFAULT_CTOR" in errors("tinyxml2::XMLElement element;\n(void)element;")

def test_reject_value_initialized_xmlelement():
    assert "TINYXML2_XMLELEMENT_DEFAULT_CTOR" in errors("tinyxml2::XMLElement element{};")

def test_allow_explicit_whitebox_ctor():
    result=errors("tinyxml2::XMLDocument doc;\ntinyxml2::XMLElement element(&doc);\n(void)element;")
    assert "TINYXML2_XMLELEMENT_DEFAULT_CTOR" not in result

def test_allow_factory_pointer():
    result=errors("tinyxml2::XMLDocument doc;\nauto* e = doc.NewElement(\"root\");\n(void)e;")
    assert result==set()

def test_reject_abstract_xmlnode():
    assert "TINYXML2_ABSTRACT_XMLNODE" in errors("tinyxml2::XMLNode node(&doc);")

def test_reject_abstract_new_xmlnode():
    assert "TINYXML2_ABSTRACT_XMLNODE" in errors("auto* node = new tinyxml2::XMLNode(&doc);")

def test_allow_pointer_to_abstract_xmlnode():
    assert "TINYXML2_ABSTRACT_XMLNODE" not in errors("tinyxml2::XMLNode* node = nullptr;")

def test_detect_malformed_cpp_string():
    assert "CPP_SYNTAX_ERROR" in errors('const char* x = "unterminated;')

def test_identical_snippets_in_comment_do_not_trigger():
    body="// tinyxml2::XMLElement element;\ntinyxml2::XMLDocument doc;\n(void)doc;"
    assert "TINYXML2_XMLELEMENT_DEFAULT_CTOR" not in errors(body)

def test_other_projects_untouched():
    assert "TINYXML2_XMLELEMENT_DEFAULT_CTOR" not in errors("unrelated::XMLElement element;")
