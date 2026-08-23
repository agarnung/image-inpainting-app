#include "scrollablemessagebox.h"

#include <QTextBrowser>

ScrollableMessageBox::ScrollableMessageBox(const QString& message, QWidget* parent)
    : QDialog(parent, Qt::WindowTitleHint)
{
    this->setWindowTitle("Help");
    this->setMinimumSize(100, 100);
    if (parent)
        this->setGeometry(parent->geometry().x() + 200, parent->geometry().y() + 100, 1000, 500);
    this->adjustSize();

    setWindowFlag(Qt::WindowStaysOnTopHint, false);

    layout = new QVBoxLayout(this);

    QTextBrowser* textEdit = new QTextBrowser(this);
    textEdit->setHtml(message);
    textEdit->setReadOnly(true);
    textEdit->setOpenExternalLinks(true);
    textEdit->setLineWrapMode(QTextEdit::WidgetWidth);
    textEdit->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);

    QString styleSheet =
        "body { font-size: 13px; font-family: Arial; color: #000; text-align: justify; margin-right: 10px; }"
        "h2 { font-size: 15px; font-weight: bold; color: #007bff; }"
        "li { margin-bottom: 8px; }"
        "td, th { padding: 4px 8px; }";

    textEdit->document()->setDefaultStyleSheet(styleSheet);

    layout->addWidget(textEdit);
}
