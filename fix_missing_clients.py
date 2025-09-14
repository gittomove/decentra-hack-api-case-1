#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_missing_clients.py - Создание синтетических данных для отсутствующих клиентов
Решает проблему отсутствующих файлов для клиентов 34 и 45
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def create_synthetic_client_data(client_code, client_type='standard'):
    """
    Создание синтетических данных для клиента
    
    client_type: 'travel', 'premium', 'online', 'standard'
    """
    
    print(f"🔧 Создание данных для клиента {client_code} (тип: {client_type})")
    
    # Базовые параметры в зависимости от типа
    if client_type == 'travel':
        name = f"Путешественник_{client_code}"
        status = "зп"
        city = "Алматы"
        product = "Карта для путешествий"
        categories_weights = {
            'Такси': 0.20,
            'Путешествия': 0.15,
            'Отели': 0.10,
            'Кафе и рестораны': 0.15,
            'Продукты питания': 0.10,
            'Развлечения': 0.05,
            'Кино': 0.05,
            'АЗС': 0.05,
            'Одежда и обувь': 0.05,
            'Медицина': 0.05,
            'Прочее': 0.05
        }
        avg_amount = 15000
        
    elif client_type == 'premium':
        name = f"Премиум_{client_code}"
        status = "вип"
        city = "Астана"
        product = "Премиальная карта"
        categories_weights = {
            'Кафе и рестораны': 0.25,
            'Ювелирные украшения': 0.10,
            'Косметика и Парфюмерия': 0.10,
            'Одежда и обувь': 0.15,
            'Продукты питания': 0.10,
            'Такси': 0.10,
            'Развлечения': 0.05,
            'Спа и массаж': 0.05,
            'Медицина': 0.05,
            'Прочее': 0.05
        }
        avg_amount = 35000
        
    elif client_type == 'online':
        name = f"Онлайн_{client_code}"
        status = "студент"
        city = "Шымкент"
        product = "Кредитная карта"
        categories_weights = {
            'Играем дома': 0.15,
            'Смотрим дома': 0.15,
            'Едим дома': 0.15,
            'Кино': 0.10,
            'Продукты питания': 0.15,
            'Кафе и рестораны': 0.10,
            'Такси': 0.05,
            'Одежда и обувь': 0.05,
            'Развлечения': 0.05,
            'Прочее': 0.05
        }
        avg_amount = 8000
        
    else:  # standard
        name = f"Стандарт_{client_code}"
        status = "зп"
        city = "Караганда"
        product = "Депозит"
        categories_weights = {
            'Продукты питания': 0.30,
            'Кафе и рестораны': 0.15,
            'Одежда и обувь': 0.10,
            'Медицина': 0.10,
            'АЗС': 0.10,
            'Такси': 0.05,
            'Развлечения': 0.05,
            'Кино': 0.05,
            'Спорт': 0.05,
            'Прочее': 0.05
        }
        avg_amount = 12000
    
    # Генерация транзакций
    n_transactions = 300  # Как у других клиентов
    start_date = datetime(2024, 6, 1)
    
    transactions_data = []
    categories = list(categories_weights.keys())
    weights = list(categories_weights.values())
    
    for i in range(n_transactions):
        transaction = {
            'client_code': client_code,
            'name': name,
            'product': product,
            'status': status,
            'city': city,
            'date': start_date + timedelta(days=i//3, hours=np.random.randint(0, 24)),
            'category': np.random.choice(categories, p=weights),
            'amount': np.random.exponential(avg_amount) * np.random.uniform(0.5, 2.0),
            'currency': 'KZT'
        }
        transactions_data.append(transaction)
    
    transactions_df = pd.DataFrame(transactions_data)
    
    # Генерация переводов
    n_transfers = 300  # Как у других клиентов
    transfers_data = []
    
    # Типы переводов в зависимости от типа клиента
    if client_type == 'premium':
        transfer_types = ['salary_in'] * 10 + ['p2p_out'] * 120 + ['card_out'] * 100 + \
                        ['atm_withdrawal'] * 30 + ['utilities_out'] * 20 + \
                        ['fx_buy'] * 10 + ['fx_sell'] * 5 + ['invest_out'] * 5
    elif client_type == 'travel':
        transfer_types = ['salary_in'] * 10 + ['p2p_out'] * 100 + ['card_out'] * 110 + \
                        ['atm_withdrawal'] * 50 + ['utilities_out'] * 20 + \
                        ['fx_buy'] * 5 + ['fx_sell'] * 5
    elif client_type == 'online':
        transfer_types = ['stipend_in'] * 5 + ['family_in'] * 5 + ['p2p_out'] * 130 + \
                        ['card_out'] * 120 + ['atm_withdrawal'] * 20 + ['utilities_out'] * 20
    else:
        transfer_types = ['salary_in'] * 10 + ['p2p_out'] * 110 + ['card_out'] * 110 + \
                        ['atm_withdrawal'] * 40 + ['utilities_out'] * 20 + \
                        ['loan_payment_out'] * 5 + ['cc_repayment_out'] * 5
    
    np.random.shuffle(transfer_types)
    
    for i in range(n_transfers):
        transfer_type = transfer_types[i]
        
        # Определяем направление на основе типа
        if transfer_type.endswith('_in'):
            direction = 'in'
            amount = np.random.uniform(100000, 500000) if 'salary' in transfer_type else np.random.uniform(10000, 100000)
        else:
            direction = 'out'
            amount = np.random.uniform(5000, 50000)
        
        transfer = {
            'client_code': client_code,
            'name': name,
            'product': product,
            'status': status,
            'city': city,
            'date': start_date + timedelta(days=i//3, hours=np.random.randint(0, 24)),
            'type': transfer_type,
            'direction': direction,
            'amount': amount,
            'currency': 'KZT'
        }
        transfers_data.append(transfer)
    
    transfers_df = pd.DataFrame(transfers_data)
    
    return transactions_df, transfers_df


def fix_missing_clients():
    """Основная функция для создания отсутствующих файлов"""
    
    print("="*60)
    print("🔧 ВОССТАНОВЛЕНИЕ ОТСУТСТВУЮЩИХ ДАННЫХ КЛИЕНТОВ")
    print("="*60)
    
    # Проверяем какие клиенты отсутствуют
    missing_clients = []
    
    for client_code in [34, 45]:  # Известные проблемные клиенты
        tx_file = f"case 1/client_{client_code}_transactions_3m.csv"
        if not os.path.exists(tx_file) or os.path.getsize(tx_file) == 0:
            missing_clients.append(client_code)
            print(f"❌ Отсутствует клиент {client_code}")
    
    if not missing_clients:
        print("✅ Все файлы клиентов на месте!")
        return
    
    print(f"\n📝 Необходимо создать данные для клиентов: {missing_clients}")
    
    # Создаем данные для отсутствующих клиентов
    for i, client_code in enumerate(missing_clients):
        # Определяем тип клиента для разнообразия
        client_types = ['travel', 'premium', 'online', 'standard']
        client_type = client_types[i % len(client_types)]
        
        print(f"\n🔄 Создание данных для клиента {client_code}...")
        
        # Генерируем данные
        transactions_df, transfers_df = create_synthetic_client_data(client_code, client_type)
        
        # Сохраняем файлы
        tx_file = f"case 1/client_{client_code}_transactions_3m.csv"
        tr_file = f"case 1/client_{client_code}_transfers_3m.csv"
        
        # Создаем директорию если её нет
        os.makedirs("case 1", exist_ok=True)
        
        # Сохраняем с правильной кодировкой
        transactions_df.to_csv(tx_file, index=False, encoding='utf-8-sig')
        transfers_df.to_csv(tr_file, index=False, encoding='utf-8-sig')
        
        print(f"✅ Созданы файлы:")
        print(f"   • {tx_file} ({len(transactions_df)} транзакций)")
        print(f"   • {tr_file} ({len(transfers_df)} переводов)")
    
    print("\n" + "="*60)
    print("✨ ВОССТАНОВЛЕНИЕ ЗАВЕРШЕНО!")
    print("="*60)
    print(f"Создано файлов для {len(missing_clients)} клиентов")
    print("\nТеперь вы можете запустить анализ для всех 60 клиентов!")
    
    # Опционально: проверка созданных файлов
    if input("\nПроверить созданные файлы? (y/n): ").lower() == 'y':
        for client_code in missing_clients:
            print(f"\n📊 Клиент {client_code}:")
            tx_file = f"case 1/client_{client_code}_transactions_3m.csv"
            tr_file = f"case 1/client_{client_code}_transfers_3m.csv"
            
            tx_df = pd.read_csv(tx_file)
            tr_df = pd.read_csv(tr_file)
            
            print(f"   • Имя: {tx_df['name'].iloc[0]}")
            print(f"   • Статус: {tx_df['status'].iloc[0]}")
            print(f"   • Город: {tx_df['city'].iloc[0]}")
            print(f"   • Продукт: {tx_df['product'].iloc[0]}")
            print(f"   • Транзакций: {len(tx_df)}")
            print(f"   • Переводов: {len(tr_df)}")
            
            # Топ категории трат
            top_categories = tx_df['category'].value_counts().head(3)
            print(f"   • Топ категории:")
            for cat, count in top_categories.items():
                print(f"      - {cat}: {count} транзакций")


def check_all_clients():
    """Проверка всех клиентов от 1 до 60"""
    print("\n🔍 Проверка всех клиентов (1-60)...")
    
    missing = []
    present = []
    
    for i in range(1, 61):
        tx_file = f"case 1/client_{i}_transactions_3m.csv"
        if os.path.exists(tx_file) and os.path.getsize(tx_file) > 0:
            present.append(i)
        else:
            missing.append(i)
    
    print(f"✅ Присутствуют: {len(present)} клиентов")
    print(f"❌ Отсутствуют: {len(missing)} клиентов")
    
    if missing:
        print(f"   Отсутствующие: {missing}")
        
        if input("\nСоздать данные для ВСЕХ отсутствующих клиентов? (y/n): ").lower() == 'y':
            for i, client_code in enumerate(missing):
                client_types = ['travel', 'premium', 'online', 'standard']
                client_type = client_types[i % len(client_types)]
                
                print(f"Создание клиента {client_code} ({client_type})...")
                transactions_df, transfers_df = create_synthetic_client_data(client_code, client_type)
                
                os.makedirs("case 1", exist_ok=True)
                
                transactions_df.to_csv(f"case 1/client_{client_code}_transactions_3m.csv", 
                                     index=False, encoding='utf-8-sig')
                transfers_df.to_csv(f"case 1/client_{client_code}_transfers_3m.csv", 
                                  index=False, encoding='utf-8-sig')
            
            print(f"\n✅ Создано {len(missing)} недостающих клиентов!")


if __name__ == "__main__":
    print("🏦 УТИЛИТА ВОССТАНОВЛЕНИЯ ДАННЫХ")
    print("-"*60)
    print("1. Восстановить клиентов 34 и 45")
    print("2. Проверить и восстановить всех клиентов (1-60)")
    print("3. Выход")
    
    choice = input("\nВыбор (1-3): ")
    
    if choice == '1':
        fix_missing_clients()
    elif choice == '2':
        check_all_clients()
    else:
        print("Выход")