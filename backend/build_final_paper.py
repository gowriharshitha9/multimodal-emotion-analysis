import docx

def create_final_paper():
    src_path = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\Paper_REVISED.docx'
    dst_path = r'C:\Users\gouri\OneDrive\Desktop\mainproject1 - Copy\Paper_FINAL.docx'

    doc = docx.Document(src_path)

    # 1 & 2. Find and remove paragraph "Fig. 5. Confusion matrix of the multimodal emotion fusion system."
    for p in list(doc.paragraphs):
        txt = p.text.strip()
        if txt == "Fig. 5. Confusion matrix of the multimodal emotion fusion system.":
            # Remove paragraph element from parent
            p._element.getparent().remove(p._element)

    # 3. Renumber figure captions and text references consistently
    for p in doc.paragraphs:
        txt = p.text.strip()
        
        # Caption for Fig 5 (was Fig 6)
        if txt.startswith("Fig. 6. Comparison of accuracy, precision, recall, and F1-score"):
            p.text = "Fig. 5. Comparison of accuracy, precision, recall, and F1-score across individual modalities, marking multimodal quantitative metrics as N/A."
            
        # Caption for Fig 6 (was Fig 7)
        if txt.startswith("Fig. 7. Performance comparison of individual and multimodal modality combinations"):
            p.text = "Fig. 6. Performance comparison of individual modalities and multi-modality combinations (Macro F1-score)."

    # 4 & 5. Clean up duplicate headings for C. Limitations and D. Future Improvements
    for i in range(len(doc.paragraphs) - 1, -1, -1):
        txt = doc.paragraphs[i].text.strip()
        
        # Handle C. Limitations
        if txt.startswith("C. Limitations\n"):
            # Strip out the leading heading and newline from the body paragraph
            doc.paragraphs[i].text = txt.replace("C. Limitations\n", "").strip()
            
        # Handle D. Future Improvements
        if txt.startswith("D. Future Improvements\n"):
            # Strip out the leading heading and newline from the body paragraph
            doc.paragraphs[i].text = txt.replace("D. Future Improvements\n", "").strip()

    # Save to Paper_FINAL.docx
    doc.save(dst_path)
    print(f"Successfully saved clean revised document to: {dst_path}")

if __name__ == '__main__':
    create_final_paper()
