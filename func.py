def highlight_critical(row):
    # Define a cor de fundo baseada na coluna 'Previsão_Futura'
    # 'target_condicao' ou o nome que você deu para a coluna de predição
    val = str(row['Previsão_Futura']).lower()
    
    if 'crit' in val:
        return ['background-color: #fee2e2; color: #991b1b'] * len(row) # Vermelho claro
    elif 'aten' in val:
        return ['background-color: #fef3c7; color: #92400e'] * len(row) # Amarelo claro
    else:
        return [''] * len(row) # Sem cor
    
    