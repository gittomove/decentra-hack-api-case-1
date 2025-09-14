#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
try1.py - Обновленная версия с обработкой ошибок
Работает даже если у некоторых клиентов нет данных
"""

import pandas as pd
import os
import sys

# Импортируем исправленную систему
from main import SimpleBankRecommender

def analyze_client(client_code=12):
    """Анализ конкретного клиента с обработкой ошибок"""
    
    print("="*60)
    print(f"🏦 АНАЛИЗ КЛИЕНТА {client_code}")
    print("="*60)
    
    # Создаем рекомендатель с автообучением
    print("\n🚀 Инициализация системы...")
    recommender = SimpleBankRecommender(auto_train=True, data_folder="case 1")
    
    # Пути к файлам (используем raw string для Windows)
    transactions_file = rf"case 1\client_{client_code}_transactions_3m.csv"
    transfers_file = rf"case 1\client_{client_code}_transfers_3m.csv"
    
    # Проверяем существование файлов
    if not os.path.exists(transactions_file):
        print(f"\n❌ Файл транзакций не найден: {transactions_file}")
        print("Попробуем другого клиента...")
        
        # Ищем любого доступного клиента
        import glob
        available_files = glob.glob("case 1/*transactions*.csv")
        if available_files:
            first_file = available_files[0]
            client_code = first_file.split('client_')[1].split('_')[0]
            print(f"✅ Найден клиент {client_code}, анализируем его...")
            transactions_file = first_file
            transfers_file = first_file.replace('transactions', 'transfers')
        else:
            print("❌ Не найдено ни одного файла с транзакциями!")
            return None
    
    try:
        # Загружаем данные
        print(f"\n📂 Загрузка данных клиента {client_code}...")
        transactions_df = pd.read_csv(transactions_file)
        
        if os.path.exists(transfers_file):
            transfers_df = pd.read_csv(transfers_file)
        else:
            print("⚠️ Файл переводов не найден, используем пустой DataFrame")
            transfers_df = pd.DataFrame()
        
        # Извлекаем информацию о клиенте
        client_info = {
            'client_code': int(client_code),
            'name': transactions_df['name'].iloc[0] if 'name' in transactions_df.columns else f'Клиент_{client_code}',
            'status': transactions_df['status'].iloc[0] if 'status' in transactions_df.columns else 'стандарт',
            'city': transactions_df['city'].iloc[0] if 'city' in transactions_df.columns else 'Алматы',
        }
        
        print(f"\n📋 Информация о клиенте:")
        print(f"   • Имя: {client_info['name']}")
        print(f"   • Статус: {client_info['status']}")
        print(f"   • Город: {client_info['city']}")
        print(f"   • Транзакций: {len(transactions_df)}")
        print(f"   • Переводов: {len(transfers_df)}")
        
        # Получаем рекомендацию
        print(f"\n🔍 Анализ финансового поведения...")
        recommendation = recommender.predict(transactions_df, transfers_df, client_info)
        
        # Выводим результат
        print("\n" + "="*60)
        print("🎯 РЕКОМЕНДАЦИЯ")
        print("="*60)
        print(f"✅ Рекомендуемый продукт: {recommendation['product_name']}")
        print(f"📊 Уверенность модели: {recommendation['confidence']:.1%}")
        print(f"💰 Ожидаемая выгода: {recommendation['monthly_benefit']:,.0f} ₸/месяц")
        
        if 'method' in recommendation:
            print(f"📝 Метод анализа: {recommendation['method']}")
        
        # Детальный анализ
        print("\n📈 Ключевые показатели:")
        features = recommendation['features']
        
        # Финансовые метрики
        print("\n💵 Финансовые метрики:")
        print(f"   • Общие траты (3 мес): {features.get('total_spend', 0):,.0f} ₸")
        print(f"   • Средний чек: {features.get('avg_transaction', 0):,.0f} ₸")
        print(f"   • Количество транзакций: {features.get('transaction_count', 0):.0f}")
        print(f"   • Оценка баланса: {features.get('balance_estimate', 0):,.0f} ₸")
        
        # Категории трат
        print("\n🛍️ Структура трат:")
        print(f"   • Путешествия и такси: {features.get('travel_pct', 0):.1%}")
        print(f"   • Премиум (рестораны и др.): {features.get('premium_pct', 0):.1%}")
        print(f"   • Онлайн сервисы: {features.get('online_pct', 0):.1%}")
        
        # Специальные операции
        print("\n💳 Специальные операции:")
        print(f"   • Снятие наличных: {features.get('atm_withdrawals', 0):,.0f} ₸")
        print(f"   • Валютные операции: {features.get('fx_operations', 0):,.0f} ₸")
        print(f"   • P2P переводы: {features.get('p2p_transfers', 0):,.0f} ₸")
        
        # Альтернативные продукты (если есть)
        if 'all_scores' in recommendation:
            print("\n🏆 Рейтинг всех продуктов:")
            scores = recommendation['all_scores']
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            for product_id, score in sorted_scores[:5]:
                product_name = recommender.products.get(product_id, {}).get('name', product_id)
                indicator = "⭐" if product_id == recommendation['product_id'] else "  "
                print(f"   {indicator} {score:5.1f} баллов - {product_name}")
        
        print("\n✨ Анализ завершен успешно!")
        return recommendation
        
    except Exception as e:
        print(f"\n❌ Ошибка при анализе: {e}")
        print("\nПопробуем альтернативный метод...")
        
        # Пробуем с минимальными данными
        try:
            if 'transactions_df' in locals():
                # Создаем минимальный набор данных
                result = recommender.rule_based_predict(
                    transactions_df if 'transactions_df' in locals() else pd.DataFrame(),
                    transfers_df if 'transfers_df' in locals() else pd.DataFrame(),
                    {'client_code': client_code, 'status': 'стандарт'}
                )
                
                print(f"\n✅ Рекомендация (rule-based): {result['product_name']}")
                print(f"📊 Уверенность: {result['confidence']:.1%}")
                return result
        except:
            pass
        
        import traceback
        traceback.print_exc()
        return None


def quick_test():
    """Быстрый тест на разных клиентах"""
    print("🧪 Быстрый тест системы\n")
    
    # Тестируем несколько клиентов
    test_clients = [12, 1, 2, 34, 45]  # Включая проблемных клиентов
    
    for client_code in test_clients:
        print(f"\n{'='*40}")
        print(f"Тест клиента {client_code}")
        print('='*40)
        
        try:
            result = analyze_client(client_code)
            if result:
                print(f"✅ Успешно: {result['product_name']}")
        except Exception as e:
            print(f"❌ Ошибка: {e}")


# Основной запуск
if __name__ == "__main__":
    # Проверяем аргументы командной строки
    if len(sys.argv) > 1:
        try:
            client_code = int(sys.argv[1])
            print(f"Анализ клиента {client_code} из командной строки")
        except:
            client_code = 12
    else:
        client_code = 12
    
    # Запускаем анализ
    result = analyze_client(client_code)
    
    # Опционально: тест других клиентов
    if input("\n\nХотите протестировать других клиентов? (y/n): ").lower() == 'y':
        quick_test()